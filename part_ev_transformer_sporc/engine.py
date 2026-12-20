"""Candidate-only two-rank training with atomic validation/continuation state."""
from copy import deepcopy
from contextlib import ExitStack,nullcontext
import math
import json
import os
import re
import shutil
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import numpy as np
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
from part_ev_fullscale.optimizer import optimizer_metadata
from .loaders import build_loader,shutdown_loaders
from part_ev_screen.data import finite_validation_loader
from part_ev_screen.precision import model_precision
from part_ev_transformer_sporc.predictions import load_selected
from part_ev_transformer_sporc.predictions import read_chunk,reclaim_prediction_temporaries
from .population import count_scope,counts_from,empty_counts,add_counts,supported
from .retention import CheckpointStore
from part_ev_frontier_sporc.memory_lifecycle import Phase


from . import protocol as P
from .config import JOB_STEM


def close_training_loaders(loaders,runtime,rank,world,run,spec):
    """A teardown failure must also block a post-budget completion audit."""
    try:
        rows=shutdown_loaders(loaders,runtime,world)
    except Exception as error:
        message=type(error).__name__+': '+str(error)
        runtime.root_call(lambda:P.write(Path(run)/'loader_failure.json',P.hashed(dict(
            production_sha256=spec['content_hash'],error=message,requires_review=True))),rank,world)
        raise
    return rows


def continuation_record(output,state,spec,*,replay_seconds=None):
    """Separate physical replay/lost-tail observations from canonical attempts."""
    job=os.environ.get('SLURM_JOB_ID','')
    if not re.fullmatch(r'[1-9][0-9]*',job):return  # Local logic fixtures have no allocation.
    path=P.run_directory(output)/'continuations.json'
    saved=P.checked(path) if path.exists() else dict(production_sha256=spec['content_hash'],sessions=[])
    if saved['production_sha256']!=spec['content_hash']:raise ValueError('Continuation history authority changed')
    rows=saved['sessions'];matches=[r for r in rows if r['job']==job]
    if replay_seconds is None:
        if matches:raise ValueError('Continuation allocation already recorded; no ambiguous re-entry')
        observed=state['step']
        for log in (Path(output)/'logs').glob((JOB_STEM+'_train*.out')):
            for line in log.read_text(encoding='utf-8',errors='replace').splitlines():
                if not line.startswith('{'):continue
                try:row=json.loads(line)
                except json.JSONDecodeError:continue
                if row.get('stage')=='training' and type(row.get('step')) is int:observed=max(observed,row['step'])
        rows.append(dict(job=job,committed_attempt=state['step'],train_replay_target_batches=state['train_batches_consumed'],
            entry_restart_sha256=P.sha(run_index) if (run_index:=P.run_directory(output)/'restart_index.json').exists() else None,
            validation_replay_target_batches=state['validation_batches_consumed'],train_batches_replayed=None,
            validation_batches_replayed=None,replay_seconds=None,
            observed_uncommitted_attempts_lower_bound=max(0,observed-state['step']),
            exact_uncommitted_attempts=None,note='Heartbeat lower bound only; hard-kill tail is not exactly observable. Replay performs no model updates.'))
    else:
        if len(matches)!=1 or matches[0]['replay_seconds'] is not None:raise ValueError('Unmatched continuation replay completion')
        matches[0]['replay_seconds']=replay_seconds
        matches[0]['train_batches_replayed']=matches[0]['train_replay_target_batches']
        matches[0]['validation_batches_replayed']=matches[0]['validation_replay_target_batches']
    P.write(path,P.hashed(dict(production_sha256=spec['content_hash'],sessions=rows)))


def audit_continuations(output,spec):
    """Authenticate replay bookkeeping, including explicitly aborted/reviewed entries."""
    from .submission import journal
    known={}
    reviewed=set()
    for path in Path(output).glob('*_submissions.json'):
        prefix=path.name[:-len('_submissions.json')]
        if prefix=='pipeline':continue
        for row in journal(output,prefix):
            if row['launch_sha256']!=spec['launch_sha256']:raise ValueError('Continuation submission authority changed')
            if row['phase']=='train' or row['phase'].startswith('train_'):known[row['job']]=row['phase']
        if prefix.startswith('resume_'):
            origin=P.checked(Path(output)/(prefix+'_origin.json'))
            if origin.get('production_sha256')!=spec['content_hash'] or origin.get('reviewed') is not True:raise ValueError('Invalid reviewed recovery authority')
            reviewed.update(origin['old_jobs'])
    history=P.checked(P.run_directory(output)/'continuations.json')
    if history['production_sha256']!=spec['content_hash'] or not history['sessions']:raise ValueError('Missing full continuation history')
    rows=history['sessions'];seen=set();previous=0
    for row in rows:
        job=row['job'];start=row['committed_attempt']
        if job not in known or job in seen or type(start) is not int or not 0<=start<=1000000:raise ValueError('Unowned/duplicate continuation allocation')
        seen.add(job)
        if row['train_replay_target_batches']!=start or row['validation_replay_target_batches']%2500 or not 0<=row['validation_replay_target_batches']<=125000:raise ValueError('Invalid native replay cursors')
        if start<previous:
            fallbacks=[P.checked(p) for p in P.run_directory(output).glob('fallback_*.json')]
            if not any(r['campaign']==spec['content_hash'] and r['previous']['state']['step']==start and r['abandoned']['state']['step']>=previous for r in fallbacks):raise ValueError('Unreviewed rollback of canonical exposure')
        previous=start
        if row['replay_seconds'] is None:
            stop_path=P.run_directory(output)/'stops'/f'{job}.json'
            stop=P.checked(stop_path) if stop_path.exists() else None
            controlled=(stop is not None and stop.get('controlled') is True and stop.get('production_sha256')==spec['content_hash'] and stop.get('restart_sha256')==row['entry_restart_sha256'])
            if not controlled and job not in reviewed:raise ValueError('Unresolved aborted replay session')
            if row['train_batches_replayed'] is not None or row['validation_batches_replayed'] is not None:raise ValueError('Partial replay represented as complete')
        elif (not math.isfinite(row['replay_seconds']) or row['replay_seconds']<0 or row['train_batches_replayed']!=start
                or row['validation_batches_replayed']!=row['validation_replay_target_batches']):raise ValueError('Incomplete replay bookkeeping')
        if type(row['observed_uncommitted_attempts_lower_bound']) is not int or row['observed_uncommitted_attempts_lower_bound']<0 or row['exact_uncommitted_attempts'] is not None:raise ValueError('Unjustified exact lost-tail claim')
    if rows[0]['committed_attempt']!=0:raise ValueError('Missing original fresh production entry')
    return history


def create(ctx):
    cfg=ctx.config;P=ctx.protocol;R=ctx.runtime;S=ctx.restart
    TASK=cfg.TASK;COUNTS=cfg.COUNTS;POLICY=cfg.POLICY;recipe=cfg.recipe
    deployment=ctx.model.deployment;audit_precision=ctx.precision.audit_precision
    classification_metrics=ctx.source('metrics').classification_metrics

    def save(store,base,opt,scaler,state,spec,loaders,rank,world):
        state['successful_updates']=state['step']-state['amp_skipped_steps']
        state['train_batches_consumed']=state['step'];state['validation_batches_consumed']=state['validated_checks']*2500
        streams=dict(train=R.all_call(lambda:loaders['train']._port_tracked.witness(),world),
            val=R.root_call(lambda:loaders['val']._port_tracked.witness(),rank,world))
        val_generator=R.root_call(lambda:loaders['val'].generator.get_state().clone(),rank,world)
        generators=dict(train=loaders['train'].generator.get_state().clone(),val=val_generator)
        payload=S.snapshot(base,opt,scaler,state,authority(spec),loader_generators=generators,world=world,streams=streams)
        if not R.agree(R.finite_state((payload['shared']['model'],payload['shared']['optimizer'],payload['rank_states'][rank]['scaler'])),
                       next(base.parameters()).device,world):raise ValueError('Nonfinite complete state; prior generation retained')
        def publish():
            P.check_storage(P.load_launch(store.root.parents[3]),production=True)
            return store.publish(payload)
        return R.root_call(publish,rank,world)

    def _validation_work(base,iterator,device,rank,world,events,*,audit=False):
        if events<=0 or events%512:raise ValueError('Complete global validation batches required')
        base.eval();scores=[];labels=[];precision=None;physical=empty_counts();diagnostics={};start=time.monotonic()
        for offset in range(0,events//512,20):
            if R.stopping(device,world):return None
            def chunk():
                nonlocal precision,physical,diagnostics
                with torch.no_grad(),model_precision(base,device,training=False):
                    for i in range(offset,min(offset+20,events//512)):
                        if R.stopped():return False
                        xs,y=R.tensors(next(iterator),device);R.input_health(xs,device,1)
                        with count_scope() as counters,ctx.observations.collect(i==0) as observed,(
                            audit_precision(base,expected_dtype=torch.float32) if audit and i==0 else nullcontext()) as trace:
                            pred=base(*xs).float()
                        physical=add_counts(physical,counts_from(counters,len(y),
                            candidate=False))
                        if len(y)!=512 or not bool(pred.isfinite().all()):raise ValueError('Invalid FP32 global validation')
                        if i==0:diagnostics={'sampled_health_bytes':R.health_bytes(observed)};precision=trace
                        scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
                return True
            if not R.root_call(chunk,rank,world):return None
        def finish():
            metric_start=time.monotonic();metric=classification_metrics(np.concatenate(scores),np.concatenate(labels))
            state_sha=R.parameter_digest(base)
            metric.update(seconds=time.monotonic()-start,metric_seconds=time.monotonic()-metric_start,
                exposure_counts=physical,diagnostics=diagnostics,model_state_sha256=state_sha)
            if audit:metric['precision']=precision
            return metric
        return R.root_call(finish,rank,world)

    def validate(base,iterator,device,rank,world,events,*,audit=False):
        # Benchmark and production use this exact lifecycle. Include entry and
        # exit cleanup/coordination in the validation walltime projection.
        start=time.monotonic()
        with Phase('validation',base,device,coordinate=lambda action:R.all_call(action,world)) as mem:
            result=_validation_work(base,iterator,device,rank,world,events,audit=audit)
        records=R.gather(dict(rank=rank,**mem),world)
        seconds=max(R.gather(time.monotonic()-start,world))
        if result is not None:result.update(seconds=seconds,memory_phase=records)
        return result

    def audit_resume(output,spec,row):
        model=ctx.model.build_model('candidate')
        try:
            S.validate_payload(row,model,authority(spec),cuda_bytes=spec['runtime']['gpu']['cuda_rng_state_bytes'],world=2)
            return verify_history(P.run_directory(output),row['state'],spec)
        finally:ctx.model.close(model)

    def audit_training(output,spec):
        run=P.run_directory(output);done=P.checked(run/'training_complete.json')
        if (run/'loader_failure.json').exists():raise ValueError('Loader shutdown failure requires review')
        if done.get('complete') is not True or done.get('task')!=TASK or done.get('production_sha256')!=spec['content_hash']:
            raise ValueError('Wrong completion authority')
        store=CheckpointStore(run,spec['content_hash']);row=store.load();state=row['state']
        if done['state']!=state or done.get('restart_index_sha256')!=P.sha(store.pointer):raise ValueError('Completion/restart differs')
        checks=verify_history(run,state,spec,complete=True);audit_resume(output,spec,row)
        audit_continuations(output,spec)
        from part_ev_transformer_sporc.streams import descriptors
        if state.get('stream_descriptors')!=descriptors(spec['inventory']):raise ValueError('Completed rank stream authority changed')
        path=run/'best_model_val.pt'
        if P.sha(path)!=state['best_checkpoint_sha256'] or done['best_checkpoint_sha256']!=state['best_checkpoint_sha256']:
            raise ValueError('Selected deployment bytes changed')
        selected=trusted_load(path)
        if (selected['deployment']!=deployment() or selected['task']!=TASK or selected['source_sha256']!=spec['source_sha256']
            or selected['production_sha256']!=spec['content_hash'] or selected['validation']!=checks[state['best_check']-1]):
            raise ValueError('Selected validation/deployment provenance changed')
        model=ctx.model.build_model('candidate')
        try:
            load_selected(model,selected['model'])
            if R.parameter_digest(model)!=selected['validation']['model_state_sha256'] or not R.finite_state(model.state_dict()):
                raise ValueError('Selected state differs from accuracy-selected checkpoint')
            inference=selected.get('inference_state',{})
            if (inference.get('precision')!='native_fp32_with_declared_architecture_sensitive_reductions' or set(inference.get('trimmers',{}))!=
                {n for n,m in model.named_modules() if hasattr(m,'_counter')}
                or any(type(v) is not int or v<0 for v in inference['trimmers'].values())):
                raise ValueError('Incomplete selected inference state')
        finally:ctx.model.close(model)
        return done,checks

    def train(output,spec,device,rank,world):
        if world!=2:raise ValueError('Two training ranks required')
        run=P.run_directory(output);store=CheckpointStore(run,spec['content_hash']);loaders={};base=None
        with ExitStack() as guard:
            R.root_call(lambda:guard.enter_context(P.file_lock(run/'.training.lock',blocking=False)) and None,rank,world)
            if R.root_call(lambda:(run/'health_failure.json').exists(),rank,world):raise ValueError('Numerical health failure requires review')
            if R.root_call(lambda:(run/'loader_failure.json').exists(),rank,world):raise ValueError('Loader shutdown failure requires review')
            if R.root_call(lambda:(run/'training_complete.json').exists(),rank,world):
                R.root_call(lambda:audit_training(output,spec),rank,world);return
            base,model,opt,scaler=R.fresh('candidate',device,world)
            guard.callback(ctx.model.close,base)
            def metadata():
                path=run/'optimizer.json';row=optimizer_metadata(base,opt)
                if path.exists() and P.read(path)!=row:raise ValueError('Ordered optimizer registration changed')
                if not path.exists():P.write(path,row)
            R.root_call(metadata,rank,world)
            row=R.all_call(store.load,world);state=initial_state()
            if row is not None:
                state=R.all_call(lambda:S.restore(row,base,opt,scaler,authority(spec),rank=rank,world=world,
                    cuda_bytes=spec['runtime']['gpu']['cuda_rng_state_bytes']),world)
                R.root_call(lambda:verify_history(run,state,spec),rank,world)
                R.root_call(store.reclaim,rank,world)
                if state['step']==1000000 and state['validated_checks']==50:
                    if state['phase']!='complete':
                        state['phase']='complete';completed=deepcopy(row)
                        completed['state']=deepcopy(state);completed['shared']['state']=deepcopy(state)
                        def publish_complete():
                            P.check_storage(P.load_launch(output),production=True);store.publish(completed)
                        R.root_call(publish_complete,rank,world)
                    R.root_call(lambda:finalize(run,store,state,spec),rank,world);return
                if (R.ATTEMPT_LIMIT is not None and state['step']>=R.ATTEMPT_LIMIT
                        and state['validated_checks']==state['step']//20000):raise SystemExit(75)
            elif R.root_call(lambda:any((run/d).exists() for d in ('restart','selected','validation')),rank,world):
                raise ValueError('Partial artifacts without a restart pointer; refuse fresh reset')
            if row is None and not R.agree(R.parameter_digest(base)==spec['initial_parameter_sha256']['candidate'],device,world):
                raise ValueError('Production must start from prepared fresh seed-101 weights')
            try:
                resources=cfg.RESOURCES
                loaders['train'],_=R.all_call(lambda:build_loader('train',spec['inventory'],256,rank=rank,
                    world_size=world,workers=resources['workers'],seed=101),world)
                def val_setup():loaders['val'],_=build_loader('val',spec['inventory'],512,workers=2,seed=101)
                R.root_call(val_setup,rank,world)
                from part_ev_transformer_sporc.streams import descriptors
                declared=descriptors(spec['inventory'])
                if row is not None and state.get('stream_descriptors')!=declared:raise ValueError('Rank sharding/normalization execution changed')
                state['stream_descriptors']=declared
                train_iter=R.all_call(lambda:ctx.source('streams').TrackedIterator(iter(loaders['train'])),world)
                loaders['train']._port_tracked=train_iter
                # Iterators must stay local; never pickle a worker-owned stream.
                holder={}
                def start_val():
                    holder['iterator']=ctx.source('streams').TrackedIterator(iter(loaders['val']));loaders['val']._port_tracked=holder['iterator']
                R.root_call(start_val,rank,world);val_iter=holder.get('iterator')
                start=time.monotonic()
                if row is not None:
                    R.root_call(lambda:continuation_record(output,state,spec),rank,world)
                    R.replay(train_iter,state['train_batches_consumed'],device,rank,world)
                    R.replay(val_iter,state['validation_batches_consumed'],device,rank,world,root_only=True)
                    R.all_call(lambda:train_iter.verify(row['rank_states'][rank]['streams']['train']),world)
                    R.root_call(lambda:val_iter.verify(row['rank_states'][0]['streams']['val']),rank,world)
                    observed_val=R.root_call(lambda:loaders['val'].generator.get_state(),rank,world)
                    S.compare(loaders['train'].generator.get_state(),row['rank_states'][rank]['loader_generators']['train'],exact=True)
                    S.compare(observed_val,row['rank_states'][rank]['loader_generators']['val'],exact=True)
                    R.all_call(lambda:S.restore_rank(row,base,rank),world)
                    elapsed=max(R.gather(time.monotonic()-start,world));state['replay_seconds']+=elapsed
                    R.root_call(lambda:continuation_record(output,state,spec,replay_seconds=elapsed),rank,world)
                else:
                    R.seed_everything(101+rank)
                    R.root_call(lambda:continuation_record(output,state,spec),rank,world)
                    R.root_call(lambda:continuation_record(output,state,spec,replay_seconds=0.),rank,world)
                    save(store,base,opt,scaler,state,spec,loaders,rank,world)
                while True:
                    if state['step']==1000000 and state['validated_checks']==50:
                        state['phase']='complete';save(store,base,opt,scaler,state,spec,loaders,rank,world)
                        R.root_call(lambda:finalize(run,store,state,spec),rank,world);return
                    if R.stopping(device,world):
                        save(store,base,opt,scaler,state,spec,loaders,rank,world)
                        if rank==0:R.log('planned_stop',step=state['step'],validated_checks=state['validated_checks'],
                            incomplete_exit=75,complete_checkpoint_saved=True,requires_reviewed_resume=True)
                        raise SystemExit(75)
                    if state['validated_checks']<state['step']//20000:
                        # Do not keep the previous rank's input tensors alive
                        # through the root-only validation phase (also safe on
                        # a resume directly at a validation boundary).
                        values=y=None
                        state['phase']='validation_pending';save(store,base,opt,scaler,state,spec,loaders,rank,world)
                        R.root_call(lambda:enforce_health(run,state),rank,world)
                        needed=spec.get('recommendation',{}).get('validation_seconds',0)/50
                        if not R.agree(time.monotonic()+needed<R.DEADLINE,device,world):raise SystemExit(75)
                        metric=validate(base,val_iter,device,rank,world,1280000)
                        if metric is None:
                            if rank==0:R.log('planned_stop',step=state['step'],validated_checks=state['validated_checks'],
                                incomplete_exit=75,validation_rollback=True,complete_checkpoint_saved=True,requires_reviewed_resume=True)
                            raise SystemExit(75)
                        R.root_call(lambda:enforce_health(run,state,validation=metric['exposure_counts']),rank,world)
                        check=state['validated_checks']+1
                        metric=P.hashed(dict(metric,check=check,step=state['step'],task=TASK,production_sha256=spec['content_hash'],
                            source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256']))
                        if metric['accuracy']>state['best_accuracy']:
                            relative=f'selected/check_{check:02d}.pt'
                            def selected():
                                path=P.owned(run,relative)
                                atomic_torch_save(dict(model=S.cpu_copy(base.state_dict()),task=TASK,deployment=deployment(),
                                    source_sha256=spec['source_sha256'],production_sha256=spec['content_hash'],validation=metric,
                                    inference_state=dict(precision='native_fp32_with_declared_architecture_sensitive_reductions',trimmers={n:m._counter for n,m in base.named_modules() if hasattr(m,'_counter')})),path)
                                P.sync_directory(path.parent);return P.sha(path)
                            checksum=R.root_call(selected,rank,world)
                            state.update(best_accuracy=metric['accuracy'],best_check=check,best_file=relative,best_checkpoint_sha256=checksum)
                        path=run/f'validation/check_{check:02d}.json'
                        def write_check():
                            if path.exists():raise ValueError('Unreconciled validation record')
                            P.write(path,metric);return P.sha(path)
                        checksum=R.root_call(write_check,rank,world)
                        state['checks'].append(dict(file=path.relative_to(run).as_posix(),sha256=checksum))
                        state['validated_checks']=check;state['validation_seconds']+=metric['seconds'];state['phase']='train'
                        state['exposure_validation']=add_counts(state['exposure_validation'],metric['exposure_counts'])
                        save(store,base,opt,scaler,state,spec,loaders,rank,world)
                        if rank==0:R.log('validation_committed',check=check,step=state['step'],accuracy=metric['accuracy'])
                        continue
                    if R.ATTEMPT_LIMIT is not None and state['step']>=R.ATTEMPT_LIMIT:
                        save(store,base,opt,scaler,state,spec,loaders,rank,world);raise SystemExit(75)
                    state['phase']='train';start=time.monotonic()
                    values,y=R.tensors(R.all_call(lambda:next(train_iter),world),device)
                    if not R.agree(len(y)==256,device,world):raise ValueError('Incomplete local training batch')
                    result=R.step(base,model,opt,scaler,values,y,state['step'],world)
                    state['exposure_train']=add_counts(state['exposure_train'],result['exposure_counts'])
                    state['step']+=1;state['amp_skipped_steps']+=result['skipped'];state['skip_window_skips']+=result['skipped'];state['successful_updates']=state['step']-state['amp_skipped_steps']
                    state['train_seconds']+=max(R.gather(time.monotonic()-start,world))
                    if rank==0 and state['step']%100==0:
                        R.log('training',step=state['step'],loss=result['loss'],validated_checks=state['validated_checks'],
                            successful_updates=state['successful_updates'],amp_skipped_steps=state['amp_skipped_steps'],
                            jets_per_second=state['step']*512/max(state['train_seconds'],1e-9))
                    if state['step']%1000==0:
                        if state['amp_skipped_steps']>=.05*state['step'] or state['skip_window_skips']>=50:raise ValueError('Excessive AMP skips')
                        state['skip_window_start']=state['step'];state['skip_window_skips']=0
                        save(store,base,opt,scaler,state,spec,loaders,rank,world)
                        statistics=R.gather(result.get('mechanism_statistics'),world)
                        if rank==0 and result['diagnostics']:R.log('mechanism',step=state['step'],raw_health_bound_bytes=R.health_bytes(result['diagnostics']),rank_statistics=statistics)
            finally:
                close_training_loaders(loaders,R,rank,world,run,spec)
    def initial_state():
        return dict(step=0,successful_updates=0,amp_skipped_steps=0,validated_checks=0,
            train_batches_consumed=0,validation_batches_consumed=0,phase='train',checks=[],
            best_accuracy=-1.,best_check=None,best_file=None,best_checkpoint_sha256=None,
            train_seconds=0.,validation_seconds=0.,replay_seconds=0.,last_health=None,skip_window_start=0,skip_window_skips=0,exposure_train=empty_counts(),exposure_validation=empty_counts())

    def authority(spec):
        return dict(production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],runtime=spec['runtime'])

    def verify_history(run,state,spec,*,complete=False):
        if len(state['checks'])!=state['validated_checks']:raise ValueError('Invalid committed check inventory')
        if add_counts(empty_counts(),state['exposure_train'])['jets']!=state['step']*512:
            raise ValueError('Training exposure population differs from attempted global batches')
        checks=[];validation_counts=empty_counts()
        for i,ref in enumerate(state['checks'],1):
            path=P.owned(run,ref['file'])
            if P.sha(path)!=ref['sha256']:raise ValueError('Committed check hash changed')
            row=P.checked(path)
            if (row['check']!=i or row['step']!=i*20000 or row['events']!=1280000
                    or row['task']!=TASK or row['production_sha256']!=spec['content_hash']
                    or row['source_sha256']!=spec['source_sha256'] or row['science_sha256']!=spec['science_sha256']
                    or not re.fullmatch(r'[0-9a-f]{64}',row['model_state_sha256'])
                    or not math.isfinite(row['accuracy']) or not 0<=row['accuracy']<=1):
                raise ValueError('Committed validation contract changed')
            checks.append(row)
            population=add_counts(empty_counts(),row['exposure_counts'])
            if population['jets']!=1280000:raise ValueError('Committed validation exposure population differs')
            validation_counts=add_counts(validation_counts,population)
        if validation_counts!=state['exposure_validation']:raise ValueError('Validation health counters differ from committed history')
        if checks:
            best=max(checks,key=lambda r:r['accuracy'])
            if state['best_check']!=best['check'] or state['best_accuracy']!=best['accuracy']:
                raise ValueError('Not the first maximum validation accuracy')
            if state['best_file']!=f"selected/check_{best['check']:02d}.pt":raise ValueError('Selected check/path identity differs')
            if P.sha(P.owned(run,state['best_file']))!=state['best_checkpoint_sha256']:
                raise ValueError('Selected weights changed')
        elif state['best_file'] is not None or state['best_check'] is not None or state['best_accuracy']!=-1:
            raise ValueError('Selection without a committed validation')
        if complete and (state['phase']!='complete' or state['step']!=1000000
                or len(checks)!=50 or state['train_batches_consumed']!=1000000
                or state['validation_batches_consumed']!=125000
                or state['successful_updates']+state['amp_skipped_steps']!=1000000
                or not 0<=state['amp_skipped_steps']<50000):
            raise ValueError('Incomplete full step/check/exposure budget')
        return checks

    def enforce_health(run,state,*,validation=None):
        # Event accounting, not an inherited causal-vector admissibility rule.
        add_counts(empty_counts(),state['exposure_train'])
        add_counts(empty_counts(),state['exposure_validation'])
        if validation is not None:add_counts(empty_counts(),validation)

    def finalize(run,store,state,spec):
        """Idempotent post-budget publication: never replay data just to finalize."""
        verify_history(run,state,spec,complete=True)
        source=P.owned(run,state['best_file']);target=run/'best_model_val.pt'
        if not target.exists() or P.sha(target)!=state['best_checkpoint_sha256']:
            fd,temp=tempfile.mkstemp(prefix='best_model_val.',suffix='.tmp',dir=run)
            try:
                with os.fdopen(fd,'wb') as dest,source.open('rb') as src:
                    shutil.copyfileobj(src,dest);dest.flush();os.fsync(dest.fileno())
                os.replace(temp,target);P.sync_directory(run)
            finally:
                if os.path.exists(temp):os.unlink(temp)
        if P.sha(target)!=state['best_checkpoint_sha256']:raise ValueError('Final selected byte copy changed')
        P.write(run/'training_complete.json',P.hashed(dict(complete=True,task=TASK,
            production_sha256=spec['content_hash'],state=state,
            best_checkpoint_sha256=state['best_checkpoint_sha256'],restart_index_sha256=P.sha(store.pointer))))

    def atomic_predictions(path,logits,labels):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        fd,temp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as stream:
                np.savez(stream,logits=logits.astype(np.float32,copy=False),labels=labels.astype(np.int64,copy=False))
                stream.flush();os.fsync(stream.fileno())
            os.replace(temp,path);P.sync_directory(path.parent)
        finally:
            if os.path.exists(temp):os.unlink(temp)

    def evaluation_metrics(directory,records,contract):
        exposure=empty_counts()
        for i,record in enumerate(records):
            side=P.checked(Path(directory)/f'file_{i:02d}.json')
            if (side['contract']!=dict(contract,file=record) or side['exposure_counts']['jets']!=record['num_entries']
                    or side['sha256']!=P.sha(Path(directory)/f'file_{i:02d}.npz')):
                raise ValueError('Prediction exposure/identity differs')
            chunk=read_chunk(directory,i,record,contract);del chunk
            exposure=add_counts(exposure,side['exposure_counts'])
        if exposure['jets']!=5000000:raise ValueError('Incomplete evaluation exposure')
        reduced=isolated_evaluation_metrics(ctx,directory,records,contract)
        return dict(reduced['metrics'],exposure_counts=exposure)

    def evaluate(output,spec,device):
        done,_=audit_training(output,spec);run=P.run_directory(output);directory=run/'full_validation'
        with P.file_lock(directory/'.evaluation.lock',blocking=False),ExitStack() as cleanup:
            reclaim_prediction_temporaries(directory)
            model=R.fresh('candidate',device,1,training_world=2)[0]
            cleanup.callback(ctx.model.close,model)
            selected=trusted_load(run/'best_model_val.pt')
            load_selected(model,selected['model']);model.eval()
            modules=dict(model.named_modules())
            for name,value in selected['inference_state']['trimmers'].items():modules[name]._counter=value
            records=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])
            if len(records)!=50 or any(r['num_entries']!=100000 for r in records):raise ValueError('Expected fifty validation files')
            contract=dict(task=TASK,production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
                          data_contents_sha256=spec['data_contents_sha256'],precision='native_fp32_with_declared_architecture_sensitive_reductions',checkpoint_sha256=done['best_checkpoint_sha256'])
            with torch.no_grad(),model_precision(model,device,training=False):
                for i,record in enumerate(records):
                    if R.stopped():raise SystemExit(75)
                    path=directory/f'file_{i:02d}.npz';side=directory/f'file_{i:02d}.json'
                    if side.exists():
                        saved=P.checked(side)
                        chunk=read_chunk(directory,i,record,contract);del chunk
                        if saved['exposure_counts']!={'jets':record['num_entries']}:
                            raise ValueError('Cached evaluation chunk changed')
                    else:
                        with Phase('evaluation_file',model,device,scope='root_only') as mem:
                            scores=[];labels=[];physical=empty_counts()
                            for batch in finite_validation_loader(spec['inventory'],record):
                                if R.stopped():raise SystemExit(75)
                                xs,y=R.tensors(batch,device);R.input_health(xs,device,1)
                                with count_scope() as counters:pred=model(*xs).float()
                                physical=add_counts(physical,counts_from(counters,len(y),
                                    candidate=False))
                                if not bool(pred.isfinite().all()):raise ValueError('Nonfinite evaluation')
                                scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
                                del xs,y,pred
                            a,y=np.concatenate(scores),np.concatenate(labels)
                            if len(y)!=record['num_entries']:raise ValueError('Incomplete finite validation file')
                            P.check_storage(P.load_launch(output),production=True)
                            atomic_predictions(path,a,y)
                        P.write(side,P.hashed(dict(contract=dict(contract,file=record),sha256=P.sha(path),exposure_counts=physical,memory_phase=mem,
                            events=len(y),logits_shape=list(a.shape),logits_dtype=str(a.dtype),labels_dtype=str(y.dtype))))
                    R.log('full_validation_file',completed=i+1,total=50)
            metrics=evaluation_metrics(directory,records,contract)
            P.write(directory/'metrics.json',P.hashed(dict(contract=contract,metrics=metrics,
                chunk_sidecar_sha256=[P.sha(directory/f'file_{i:02d}.json') for i in range(50)])))

    def report(output,spec):
        done,checks=audit_training(output,spec);run=P.run_directory(output)
        saved=P.checked(run/'full_validation/metrics.json')
        records=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])
        contract=dict(task=TASK,production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
                      data_contents_sha256=spec['data_contents_sha256'],precision='native_fp32_with_declared_architecture_sensitive_reductions',checkpoint_sha256=done['best_checkpoint_sha256'])
        if saved['contract']!=contract:raise ValueError('Evaluation report authority changed')
        if saved.get('chunk_sidecar_sha256')!=[P.sha(run/f'full_validation/file_{i:02d}.json') for i in range(50)]:
            raise ValueError('Evaluation sidecar inventory changed')
        observed=evaluation_metrics(run/'full_validation',records,contract)
        if saved['metrics']!=observed:raise ValueError('Stored metrics disagree with predictions')
        from .status import allocated_cost
        result=P.hashed(dict(complete=True,task=TASK,parameters=COUNTS['candidate'],
            production_sha256=spec['content_hash'],launch_sha256=spec['launch_sha256'],
            selected_check=done['state']['best_check'],training=done['state'],checks=checks,
            deployment=deployment(),parameter_inventory=spec['model_inventories']['candidate'],
            continuation_history=P.checked(run/'continuations.json') if (run/'continuations.json').exists() else None,
            runtime=spec['runtime'],storage=dict(observed_output_bytes=P.used_bytes(output),
                observed_run_bytes=P.used_bytes(run),owned_remaining=P.check_storage(P.load_launch(output),production=True),
                note='Observed post-evaluation size, not a continuously sampled filesystem high-water mark.'),
            metrics=observed,allocated_cost=allocated_cost(output),independent_test=False,comparison='unavailable',
            note='Candidate-only, seed 101; full validation overlaps selection. No matched-control or independent-test claim.'))
        directory=Path(output)/'production/reports';P.write(directory/'report.json',result)
        lines=['# '+cfg.title+' - SPORC','',result['note'],'',
            f"Parameters: {COUNTS['candidate']:,}; selected check: {result['selected_check']}; accuracy: {100*observed['accuracy']:.4f}%.",
            '', 'Comparison unavailable; no donor result was guessed.', '',
            'Raw class-wise rejection counts/intervals and complete learning history are in report.json.',
            'Training timers exclude queue/startup/replay and some checkpoint overhead; they are not total allocated GPU-hours.','']
        lines+=['## Training-time validation','','Check | Attempt | Accuracy','--- | ---: | ---:']
        lines += [f"{r['check']} | {r['step']:,} | {100*r['accuracy']:.4f}%" for r in checks]
        lines+=['','Full validation accuracy is distinct from the selection curve above.',
                'Class-wise rejection includes undefined zero-survivor cases and conditional counting intervals in the JSON.',
                'Allocated GPU-hours (including benchmark/retries): '+str(result['allocated_cost']['gpu_hours']),
                '', 'Architecture, source/evidence hashes, parameter inventory, runtime and owned storage are in the JSON.','']
        directory.mkdir(parents=True,exist_ok=True);(directory/'report.md').write_text('\n'.join(lines),encoding='utf-8')
        return result

    exports=locals()
    return SimpleNamespace(**{n:exports[n] for n in ('initial_state','authority','save','validate','verify_history',
        'enforce_health','finalize','train','audit_resume','audit_training','atomic_predictions','evaluation_metrics','evaluate','report')})



def audit_training(*a,**kw):
    from .context import context
    return context().engine.audit_training(*a,**kw)

def verify_history(*a,**kw):
    from .context import context
    return context().engine.verify_history(*a,**kw)

def authority(spec):return dict(production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],runtime=spec['runtime'])

def isolated_evaluation_metrics(ctx,directory,records,contract):
    """Native field reducer, governed by this execution's stop/deadline state."""
    import multiprocessing
    import queue
    from part_ev_transformer_sporc.predictions import _evaluation_metric_child
    R=ctx.runtime;mp=multiprocessing.get_context('spawn');channel=mp.Queue(maxsize=1)
    child=mp.Process(target=_evaluation_metric_child,args=(str(directory),records,contract,channel))
    start=time.monotonic();child.start()
    try:
        while True:
            if R.stopped():raise SystemExit(75)
            try:row=channel.get(timeout=1);break
            except queue.Empty:
                if not child.is_alive():raise ValueError('Metric child exited without complete authenticated output')
        child.join(timeout=10)
        if child.exitcode!=0 or row.get('passed') is not True:raise ValueError('Isolated final metric reduction failed: '+str(row))
        if row['checkpoint_sha256']!=contract['checkpoint_sha256']:raise ValueError('Metric child checkpoint changed')
        row['seconds']=time.monotonic()-start;return row
    finally:
        if child.is_alive():child.terminate();child.join(timeout=10)
        channel.close();channel.join_thread()
