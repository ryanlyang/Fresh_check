"""Candidate-only full training with a durable validation commit point."""
from copy import deepcopy
from contextlib import nullcontext
import math
import multiprocessing
import os
import queue
import json
import re
import shutil
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load,seed_everything
from part_ev_fullscale.optimizer import optimizer_metadata
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_screen.data import finite_validation_loader
from part_ev_screen.precision import model_precision
from . import protocol as P,runtime as R,restart as S
from .config import TASK,COUNTS,POLICY,recipe
from .model import deployment
from .precision import audit_precision
from .retention import CheckpointStore,state_summary
from .metrics import classification_metrics
from .streams import TrackedIterator,descriptors

def initial_state():
    return dict(step=0,successful_updates=0,amp_skipped_steps=0,validated_checks=0,
        train_batches_consumed=0,validation_batches_consumed=0,phase='train',checks=[],
        best_accuracy=-1.,best_check=None,best_file=None,best_checkpoint_sha256=None,
        train_seconds=0.,validation_seconds=0.,replay_seconds=0.,last_health=None,
        skip_window_start=0,skip_window_skips=0)

def authority(spec):
    return dict(production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],runtime=spec['runtime'])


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
        for log in (Path(output)/'logs').glob('evreciprocalrefinement_tigris_train*.out'):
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

def save(store,model,opt,scaler,state,spec,loaders):
    model.validate_buffers()
    state['successful_updates']=state['step']-state['amp_skipped_steps']
    state['train_batches_consumed']=state['step']
    state['validation_batches_consumed']=state['validated_checks']*2500
    state['streams']={k:v.refinement_iterator.witness() for k,v in loaders.items()}
    if state['streams']['train']['consumed']!=state['step'] or state['streams']['val']['consumed']!=state['validation_batches_consumed']:
        raise ValueError('Logical stream cursor differs from scientific budget')
    payload=S.snapshot(model,opt,scaler,state,authority(spec),
                       loader_generators={k:v.generator.get_state() for k,v in loaders.items()})
    if not R.finite_state((payload['model'],payload['optimizer'],payload['scaler'])):
        raise ValueError('Nonfinite complete state; last good generation retained')
    P.check_storage(P.load_launch(store.root.parents[3]),production=True)
    return store.publish(payload)

def validate(model,iterator,device,events,*,audit=False):
    if events<=0 or events%512:raise ValueError('Complete validation batches required')
    model.eval();scores=[];labels=[];precision=None;start=time.monotonic()
    with torch.no_grad(),model_precision(model,device,training=False):
        for index in range(events//512):
            if R.stopped():return None
            values,y=R.tensors(next(iterator),device);R.input_health(values,y)
            with (audit_precision(model,expected_dtype=torch.float32) if audit and index==0 else nullcontext()) as observed:
                output=model(*values).float()
            if len(y)!=512 or not bool(output.isfinite().all()):raise ValueError('Invalid FP32 validation')
            scores.append(output.cpu().numpy());labels.append(y.cpu().numpy())
            if audit and index==0:precision=observed
    metric_start=time.monotonic();result=classification_metrics(np.concatenate(scores),np.concatenate(labels))
    result.update(seconds=time.monotonic()-start,metric_seconds=time.monotonic()-metric_start)
    if audit:result['precision']=precision
    return result

def verify_history(run,state,spec,*,complete=False):
    if len(state['checks'])!=state['validated_checks']:raise ValueError('Invalid committed check inventory')
    checks=[]
    for i,ref in enumerate(state['checks'],1):
        path=P.owned(run,ref['file'])
        if P.sha(path)!=ref['sha256']:raise ValueError('Committed check hash changed')
        row=P.checked(path)
        if (row['check']!=i or row['step']!=i*20000 or row['events']!=1280000
                or row['task']!=TASK or row['production_sha256']!=spec['content_hash']
                or not math.isfinite(row['accuracy']) or not 0<=row['accuracy']<=1):
            raise ValueError('Committed validation contract changed')
        checks.append(row)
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
        production_sha256=spec['content_hash'],state=state_summary(state),
        best_checkpoint_sha256=state['best_checkpoint_sha256'],restart_index_sha256=P.sha(store.pointer))))

def train(output,spec,device):
    run=P.run_directory(output);store=CheckpointStore(run,spec['content_hash'])
    with P.file_lock(run/'.training.lock',blocking=False):
        if (run/'training_complete.json').exists():audit_training(output,spec);return
        model,opt,scaler=R.fresh('candidate',device);loaders={}
        metadata=optimizer_metadata(model,opt);meta=run/'optimizer.json'
        if meta.exists() and P.read(meta)!=metadata:raise ValueError('Ordered optimizer registration changed')
        if not meta.exists():P.write(meta,metadata)
        row=store.load();state=initial_state()
        if row is not None:
            state=S.restore(row,model,opt,scaler,authority(spec),apply_rng=False,
                            cuda_bytes=spec['runtime']['gpu']['cuda_rng_state_bytes'])
            verify_history(run,state,spec)
            store.reclaim()  # Discard only artifacts outside the authoritative pointer.
            if state['step']==1000000 and state['validated_checks']==50:
                if state['phase']!='complete':
                    state['phase']='complete'
                    completed=deepcopy(row);completed['state']=deepcopy(state)
                    # No replay/model operation occurred: preserve saved RNG,
                    # trimmer and module modes, not fresh constructor state.
                    P.check_storage(P.load_launch(output),production=True)
                    store.publish(completed)
                finalize(run,store,state,spec);return
            if (R.ATTEMPT_LIMIT is not None and state['step']>=R.ATTEMPT_LIMIT
                    and state['validated_checks']==state['step']//20000):
                # Completed work does not replay loaders during reviewed recovery.
                raise SystemExit(75)
        elif any((run/d).exists() for d in ('restart','selected','validation')):
            raise ValueError('Artifacts without a restart pointer; never reset a partial run')
        if row is None and R.parameter_digest(model)!=spec['initial_parameter_sha256']['candidate']:
            raise ValueError('Production must start from authenticated fresh seed-101 initialization')
        try:
            declared=descriptors(spec['inventory'])
            if row is not None and state.get('stream_descriptors')!=declared:raise ValueError('Continuous stream membership/seeding changed')
            state['stream_descriptors']=declared
            for split in ('train','val'):
                loaders[split],_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
            for loader in loaders.values():loader.refinement_iterator=TrackedIterator(iter(loader))
            train_iter,val_iter=loaders['train'].refinement_iterator,loaders['val'].refinement_iterator
            replay_start=time.monotonic()
            if row is not None:
                continuation_record(output,state,spec)
                R.replay(train_iter,state['train_batches_consumed']);R.replay(val_iter,state['validation_batches_consumed'])
                for split,loader in loaders.items():
                    loader.refinement_iterator.verify(state['streams'][split])
                    S.compare(loader.generator.get_state(),row['loader_generators'][split],exact=True)
                S.restore_rng_modes(model,row);elapsed=time.monotonic()-replay_start
                state['replay_seconds']+=elapsed;continuation_record(output,state,spec,replay_seconds=elapsed)
            else:
                seed_everything(101)
                continuation_record(output,state,spec);continuation_record(output,state,spec,replay_seconds=0.)
                save(store,model,opt,scaler,state,spec,loaders)
            while True:
                if state['step']==1000000 and state['validated_checks']==50:
                    state['phase']='complete';save(store,model,opt,scaler,state,spec,loaders)
                    finalize(run,store,state,spec);return
                if R.stopped():
                    save(store,model,opt,scaler,state,spec,loaders);raise SystemExit(75)
                if state['validated_checks']<state['step']//20000:
                    state['phase']='validation_pending';save(store,model,opt,scaler,state,spec,loaders)
                    required=spec.get('recommendation',{}).get('validation_seconds',0)/50
                    if time.monotonic()+required>=R.DEADLINE:raise SystemExit(75)
                    metric=validate(model,val_iter,device,1280000)
                    if metric is None:raise SystemExit(75)  # Preserve the pre-validation cursor/state.
                    check=state['validated_checks']+1
                    metric=P.hashed(dict(metric,check=check,step=state['step'],task=TASK,
                                          production_sha256=spec['content_hash']))
                    if metric['accuracy']>state['best_accuracy']:
                        relative=f'selected/check_{check:02d}.pt';path=P.owned(run,relative)
                        P.check_storage(P.load_launch(output),production=True)
                        atomic_torch_save(dict(model=S.cpu_copy(model.state_dict()),task=TASK,
                            deployment=deployment(),source_sha256=spec['source_sha256'],
                            production_sha256=spec['content_hash'],validation=metric,
                            inference_state=dict(precision='native_fp32',trimmers={n:m._counter for n,m in model.named_modules()
                                                                           if hasattr(m,'_counter')})),path)
                        P.sync_directory(path.parent)
                        state.update(best_accuracy=metric['accuracy'],best_check=check,best_file=relative,
                                     best_checkpoint_sha256=P.sha(path))
                    path=run/f'validation/check_{check:02d}.json'
                    if path.exists():raise ValueError('Unreconciled validation record; refuse overwrite')
                    P.write(path,metric)
                    state['checks'].append(dict(file=path.relative_to(run).as_posix(),sha256=P.sha(path)))
                    state['validated_checks']=check;state['validation_seconds']+=metric['seconds'];state['phase']='train'
                    save(store,model,opt,scaler,state,spec,loaders)
                    R.log('validation_committed',check=check,step=state['step'],accuracy=metric['accuracy'])
                    continue
                if R.ATTEMPT_LIMIT is not None and state['step']>=R.ATTEMPT_LIMIT:
                    save(store,model,opt,scaler,state,spec,loaders);raise SystemExit(75)
                state['phase']='train';start=time.monotonic()
                values,truth=R.tensors(next(train_iter),device)
                if len(truth)!=512:raise ValueError('Incomplete training batch')
                result=R.step(model,opt,scaler,values,truth,state['step'])
                if result['diagnostics']:state['last_health']=deepcopy(result['diagnostics'])
                state['step']+=1;state['amp_skipped_steps']+=result['skipped']
                state['skip_window_skips']+=result['skipped']
                state['successful_updates']=state['step']-state['amp_skipped_steps']
                state['train_seconds']+=time.monotonic()-start
                if state['step']%100==0:
                    R.log('training',task=TASK,step=state['step'],loss=result['loss'],
                        successful_updates=state['successful_updates'],amp_skipped_steps=state['amp_skipped_steps'],
                        jets_per_second=state['step']*512/max(state['train_seconds'],1e-9))
                if state['step']%1000==0:
                    if state['skip_window_skips']>=50 or state['amp_skipped_steps']>=.05*state['step']:raise ValueError('Excessive AMP skips in global checkpoint window')
                    state['skip_window_start']=state['step'];state['skip_window_skips']=0
                    save(store,model,opt,scaler,state,spec,loaders)
                    if result['diagnostics']:
                        from .health import summary
                        R.log('candidate',step=state['step'],stages=summary(result['diagnostics'],result['refinement_statistics']))
        finally:
            for loader in loaders.values():shutdown_loader(loader)

def audit_training(output,spec):
    run=P.run_directory(output)
    if not (run/'training_complete.json').is_file():raise ValueError('Missing authenticated full training completion')
    done=P.checked(run/'training_complete.json')
    if done.get('complete') is not True or done.get('task')!=TASK or done.get('production_sha256')!=spec['content_hash']:
        raise ValueError('Wrong training completion authority')
    store=CheckpointStore(run,spec['content_hash']);row=store.load();state=row['state']
    if done['state']!=state_summary(state) or P.sha(store.pointer)!=done['restart_index_sha256']:
        raise ValueError('Completion/restart state differs')
    checks=verify_history(run,state,spec,complete=True)
    audit_continuations(output,spec)
    if state.get('stream_descriptors')!=descriptors(spec['inventory']):raise ValueError('Completed stream authority changed')
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'))
    S.validate_payload(row,model,authority(spec),cuda_bytes=spec['runtime']['gpu']['cuda_rng_state_bytes'])
    path=run/'best_model_val.pt'
    if P.sha(path)!=done['best_checkpoint_sha256'] or done['best_checkpoint_sha256']!=state['best_checkpoint_sha256']:
        raise ValueError('Final selected payload changed')
    selected=trusted_load(path)
    if (selected['deployment']!=deployment() or selected['task']!=TASK
            or selected['source_sha256']!=spec['source_sha256']
            or selected['production_sha256']!=spec['content_hash']
            or selected['validation']!=checks[state['best_check']-1]):
        raise ValueError('Selected checkpoint provenance differs')
    load_selected(model,selected['model'])
    inference=selected.get('inference_state',{})
    if (inference.get('precision')!='native_fp32' or
            set(inference.get('trimmers',{}))!={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            or any(type(v) is not int or v<0 for v in inference['trimmers'].values())):
        raise ValueError('Missing selected native inference/trimming state')
    if not R.finite_state(model.state_dict()):raise ValueError('Nonfinite selected state')
    return done,checks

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


def load_selected(model,saved):
    expected=model.state_dict()
    if set(saved)!=set(expected) or any(saved[n].shape!=v.shape or saved[n].dtype!=v.dtype for n,v in expected.items()):
        raise ValueError('Selected whole-model tensor layout/precision differs')
    model.load_state_dict(saved,strict=True);model.validate_buffers()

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
    from part_ev_fullscale.data import CLASSES as FILE_CLASSES
    expected={f'{label}_{i:03d}.root' for label in FILE_CLASSES for i in range(120,125)}
    if len(records)!=50 or {r['name'] for r in records}!=expected or any(r['num_entries']!=100000 for r in records):
        raise ValueError('Exact fifty distinct full validation files required')
    class_index={'ZJetsToNuNu':0,'HToBB':1,'HToCC':2,'HToGG':3,'HToWW4Q':4,'HToWW2Q1L':5,'ZToQQ':6,'WToQQ':7,'TTBar':8,'TTBarLep':9}
    scores=[];labels=[]
    for i,record in enumerate(records):
        if not (Path(directory)/f'file_{i:02d}.json').is_file() or not (Path(directory)/f'file_{i:02d}.npz').is_file():raise ValueError('Incomplete evaluation chunks')
        side=P.checked(Path(directory)/f'file_{i:02d}.json');path=Path(directory)/f'file_{i:02d}.npz'
        expected=dict(contract,file=record)
        if side['contract']!=expected or side['sha256']!=P.sha(path):raise ValueError('Evaluation chunk identity changed')
        with np.load(path,allow_pickle=False) as saved:
            a,y=saved['logits'],saved['labels']
            if (a.shape!=(record['num_entries'],10) or a.dtype!=np.float32 or y.shape!=(len(a),)
                    or y.dtype!=np.int64 or not np.isfinite(a).all() or np.any(y<0) or np.any(y>=10)):
                raise ValueError('Invalid evaluation predictions')
            if not np.all(y==class_index[record['name'].rsplit('_',1)[0]]):raise ValueError('Prediction label/file population differs')
            scores.append(a);labels.append(y)
    a,y=np.concatenate(scores),np.concatenate(labels)
    if len(y)!=5000000 or not np.array_equal(np.bincount(y,minlength=10),np.full(10,500000)):
        raise ValueError('Need the complete balanced 5M validation population')
    return classification_metrics(a,y,rejection=True)


def _evaluation_metric_child(directory,records,contract,channel):
    """Fresh CPU address space, including its own chunk authentication."""
    os.environ['CUDA_VISIBLE_DEVICES']=''
    try:
        from .diagnostics import memory
        from .evidence import process_peak
        start=time.monotonic();metrics=evaluation_metrics(directory,records,contract)
        observed=memory()
        if process_peak(observed)>8*2**30:raise ValueError('Final metric child exceeds 8-GiB allowance')
        channel.put(dict(passed=True,metrics=metrics,host=observed,seconds=time.monotonic()-start,
            isolated_cpu_process=True,checkpoint_sha256=contract['checkpoint_sha256']))
    except BaseException as error:channel.put(dict(passed=False,error=f'{type(error).__name__}: {error}'))


def isolated_evaluation_metrics(directory,records,contract):
    context=multiprocessing.get_context('spawn');channel=context.Queue(maxsize=1)
    child=context.Process(target=_evaluation_metric_child,args=(str(directory),records,contract,channel))
    start=time.monotonic();child.start()
    try:
        while True:
            if R.stopped():raise SystemExit(75)
            try:row=channel.get(timeout=1);break
            except queue.Empty:
                if not child.is_alive():raise ValueError('Metric child exited without authenticated complete output')
        child.join(timeout=10)
        if child.exitcode!=0 or row.get('passed') is not True:raise ValueError('Isolated final metric reduction failed: '+str(row))
        row['seconds']=time.monotonic()-start
        if row['checkpoint_sha256']!=contract['checkpoint_sha256']:raise ValueError('Metric child checkpoint changed')
        return row
    finally:
        if child.is_alive():child.terminate();child.join(timeout=10)
        channel.close();channel.join_thread()

def evaluate(output,spec,device):
    done,_=audit_training(output,spec);run=P.run_directory(output);directory=run/'full_validation'
    with P.file_lock(directory/'.evaluation.lock',blocking=False):
        model=R.fresh('candidate',device)[0]
        selected=trusted_load(run/'best_model_val.pt')
        load_selected(model,selected['model']);model.eval()
        modules=dict(model.named_modules())
        for name,value in selected['inference_state']['trimmers'].items():modules[name]._counter=value
        records=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])
        if len(records)!=50 or any(r['num_entries']!=100000 for r in records):raise ValueError('Expected fifty validation files')
        contract=dict(task=TASK,production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
                      checkpoint_sha256=done['best_checkpoint_sha256'])
        with torch.no_grad(),model_precision(model,device,training=False):
            for i,record in enumerate(records):
                if R.stopped():raise SystemExit(75)
                path=directory/f'file_{i:02d}.npz';side=directory/f'file_{i:02d}.json'
                if side.exists():
                    saved=P.checked(side)
                    if saved['contract']!=dict(contract,file=record) or saved['sha256']!=P.sha(path):
                        raise ValueError('Cached evaluation chunk changed')
                else:
                    scores=[];labels=[]
                    for batch in finite_validation_loader(spec['inventory'],record):
                        if R.stopped():raise SystemExit(75)
                        xs,y=R.tensors(batch,device);R.input_health(xs,y);pred=model(*xs).float()
                        if not bool(pred.isfinite().all()):raise ValueError('Nonfinite evaluation')
                        scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
                    a,y=np.concatenate(scores),np.concatenate(labels)
                    if len(y)!=record['num_entries']:raise ValueError('Incomplete finite validation file')
                    P.check_storage(P.load_launch(output),production=True)
                    atomic_predictions(path,a,y)
                    P.write(side,P.hashed(dict(contract=dict(contract,file=record),sha256=P.sha(path))))
                R.log('full_validation_file',completed=i+1,total=50)
        reduction=isolated_evaluation_metrics(directory,records,contract)
        P.write(directory/'metrics.json',P.hashed(dict(contract=contract,metrics=reduction['metrics'],reduction=reduction,
            chunk_sidecar_sha256=[P.sha(directory/f'file_{i:02d}.json') for i in range(50)])))

def report(output,spec):
    done,checks=audit_training(output,spec);run=P.run_directory(output)
    saved=P.checked(run/'full_validation/metrics.json')
    records=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])
    contract=dict(task=TASK,production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
                  checkpoint_sha256=done['best_checkpoint_sha256'])
    if saved['contract']!=contract:raise ValueError('Evaluation report authority changed')
    if saved.get('chunk_sidecar_sha256')!=[P.sha(run/f'full_validation/file_{i:02d}.json') for i in range(50)]:
        raise ValueError('Evaluation sidecar inventory changed')
    reduction=isolated_evaluation_metrics(run/'full_validation',records,contract);observed=reduction['metrics']
    if saved['metrics']!=observed:raise ValueError('Stored metrics disagree with predictions')
    from .status import allocated_cost
    from part_ev_tigris_direct import pipeline as direct
    unmeasured=direct.enabled(spec)
    result=P.hashed(dict(complete=True,task=TASK,parameters=COUNTS['candidate'],
        **({'direct_training':direct.policy()} if unmeasured else {}),
        production_sha256=spec['content_hash'],launch_sha256=spec['launch_sha256'],
        selected_check=done['state']['best_check'],training=done['state'],checks=checks,
        deployment=deployment(),parameter_inventory=spec['model_inventories']['candidate'],
        continuation_history=P.checked(run/'continuations.json') if (run/'continuations.json').exists() else None,
        runtime=spec['runtime'],storage=dict(observed_output_bytes=P.used_bytes(output),
            observed_run_bytes=P.used_bytes(run),owned_remaining=P.check_storage(P.load_launch(output),production=True),
            note='Observed post-evaluation size, not a continuously sampled filesystem high-water mark.'),
        metrics=observed,allocated_cost=allocated_cost(output),independent_test=False,comparison='unavailable',
        note=('Benchmark skipped. No benchmark admission. ' if unmeasured else '')+'Candidate-only, seed 101; full validation overlaps selection. No matched-control or independent-test claim.'))
    directory=Path(output)/'production/reports';P.write(directory/'reciprocal_refinement_report.json',result)
    lines=['# Reciprocal energy refinement attention','',result['note'],'',
        f"Parameters: {COUNTS['candidate']:,}; selected check: {result['selected_check']}; accuracy: {100*observed['accuracy']:.4f}%.",
        '', 'Comparison unavailable; no donor result was guessed.', '',
        'Raw class-wise rejection counts/intervals and complete learning history are in reciprocal_refinement_report.json.',
        'Training timers exclude queue/startup/replay and some checkpoint overhead; they are not total allocated GPU-hours.','']
    lines+=['## Training-time validation','','Check | Attempt | Accuracy','--- | ---: | ---:']
    lines += [f"{r['check']} | {r['step']:,} | {100*r['accuracy']:.4f}%" for r in checks]
    lines+=['','Full validation accuracy is distinct from the selection curve above.',
            'Class-wise rejection includes undefined zero-survivor cases and conditional counting intervals in the JSON.',
            ('Allocated GPU-hours (including retries): ' if unmeasured else 'Allocated GPU-hours (including benchmark/retries): ')+str(result['allocated_cost']['gpu_hours']),
            '', 'Architecture, source/evidence hashes, parameter inventory, runtime and owned storage are in the JSON.','']
    directory.mkdir(parents=True,exist_ok=True);(directory/'reciprocal_refinement_report.md').write_text('\n'.join(lines),encoding='utf-8')
    return result
