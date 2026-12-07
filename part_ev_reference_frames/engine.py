"""Candidate-only full training with a durable validation commit point."""
from copy import deepcopy
from contextlib import nullcontext
import math
import os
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
from .retention import CheckpointStore
from .metrics import classification_metrics
from .observations import collect,count_scope,counts_from,empty_counts,add_counts,supported

def initial_state():
    return dict(step=0,successful_updates=0,amp_skipped_steps=0,validated_checks=0,
        train_batches_consumed=0,validation_batches_consumed=0,phase='train',checks=[],
        best_accuracy=-1.,best_check=None,best_file=None,best_checkpoint_sha256=None,
        train_seconds=0.,validation_seconds=0.,replay_seconds=0.,physical_train=empty_counts(),physical_validation=empty_counts())

def authority(spec):
    return dict(production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],runtime=spec['runtime'])

def save(store,model,opt,scaler,state,spec,loaders):
    state['successful_updates']=state['step']-state['amp_skipped_steps']
    state['train_batches_consumed']=state['step']
    state['validation_batches_consumed']=state['validated_checks']*2500
    payload=S.snapshot(model,opt,scaler,state,authority(spec),
                       loader_generators={k:v.generator.get_state() for k,v in loaders.items()})
    if not R.finite_state((payload['model'],payload['optimizer'],payload['scaler'])):
        raise ValueError('Nonfinite complete state; last good generation retained')
    P.check_storage(P.load_launch(store.root.parents[3]),production=True)
    return store.publish(payload)

def validate(model,iterator,device,events,*,audit=False):
    if events<=0 or events%512:raise ValueError('Complete validation batches required')
    model.eval();scores=[];labels=[];precision=None;start=time.monotonic();first_diagnostics={};physical=empty_counts()
    with torch.no_grad(),model_precision(model,device,training=False):
        for index in range(events//512):
            if R.stopped():return None
            values,y=R.tensors(next(iterator),device);R.input_health(values,y)
            with count_scope() as counters,collect(index==0) as diagnostics,(audit_precision(model,expected_dtype=torch.float32) if audit and index==0 else nullcontext()) as observed:
                output=model(*values).float()
            physical=add_counts(physical,counts_from(counters,len(y),candidate=model.study_architecture=='frames'))
            if index==0:first_diagnostics=diagnostics
            if len(y)!=512 or not bool(output.isfinite().all()):raise ValueError('Invalid FP32 validation')
            scores.append(output.cpu().numpy());labels.append(y.cpu().numpy())
            if audit and index==0:precision=observed
    metric_start=time.monotonic();result=classification_metrics(np.concatenate(scores),np.concatenate(labels))
    state_sha256=R.parameter_digest(model)
    result.update(seconds=time.monotonic()-start,metric_seconds=time.monotonic()-metric_start,
        diagnostics=first_diagnostics,physical_counts=physical,model_state_sha256=state_sha256)
    if audit:result['precision']=precision
    return result

def verify_history(run,state,spec,*,complete=False):
    if len(state['checks'])!=state['validated_checks']:raise ValueError('Invalid committed check inventory')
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
        population=add_counts(empty_counts(),row['physical_counts'])
        if population['jets']!=1280000:raise ValueError('Committed physical validation population differs')
        validation_counts=add_counts(validation_counts,population)
    if validation_counts!=state['physical_validation']:raise ValueError('Validation health counters differ from committed history')
    if checks:
        best=max(checks,key=lambda r:r['accuracy'])
        if state['best_check']!=best['check'] or state['best_accuracy']!=best['accuracy']:
            raise ValueError('Not the first maximum validation accuracy')
        if P.sha(P.owned(run,state['best_file']))!=state['best_checkpoint_sha256']:
            raise ValueError('Selected weights changed')
    elif state['best_file'] is not None or state['best_check'] is not None or state['best_accuracy']!=-1:
        raise ValueError('Selection without a committed validation')
    if complete and (state['phase']!='complete' or state['step']!=1000000
            or len(checks)!=50 or state['train_batches_consumed']!=1000000
            or state['validation_batches_consumed']!=125000
            or state['successful_updates']+state['amp_skipped_steps']!=1000000
            or not 0<=state['amp_skipped_steps']<=50000):
        raise ValueError('Incomplete full step/check/exposure budget')
    return checks

def enforce_health(run,state,*,validation=None):
    """Check cumulative populations only, preserving the pre-validation cursor.

    A failed validation is not committed/selected. Its authenticated health
    evidence is retained, while the existing pre-check restart stays authoritative.
    """
    train=state['physical_train'];val=state['physical_validation'] if validation is None else add_counts(state['physical_validation'],validation)
    if not supported(train) or not supported(val):
        P.write(Path(run)/'health_failure.json',P.hashed(dict(reason='unsupported_noncausal_cumulative_ceiling',
            attempted_step=state['step'],train=train,validation=val,ceiling=POLICY['max_unsupported_fraction'],
            requires_new_review=True)))
        raise ValueError('Unsupported noncausal population exceeds 0.1%; safe restart retained, data/physics review required')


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

def train(output,spec,device):
    run=P.run_directory(output);store=CheckpointStore(run,spec['content_hash'])
    with P.file_lock(run/'.training.lock',blocking=False):
        if (run/'health_failure.json').exists():raise ValueError('Physical health failure requires data/physics review, not automatic continuation')
        if (run/'training_complete.json').exists():audit_training(output,spec);return
        model,opt,scaler=R.fresh('frames',device);loaders={}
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
        elif any((run/d).exists() for d in ('restart','selected','validation')):
            raise ValueError('Artifacts without a restart pointer; never reset a partial run')
        try:
            for split in ('train','val'):
                loaders[split],_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
            train_iter,val_iter=iter(loaders['train']),iter(loaders['val'])
            replay_start=time.monotonic()
            if row is not None:
                R.replay(train_iter,state['train_batches_consumed']);R.replay(val_iter,state['validation_batches_consumed'])
                for split,loader in loaders.items():
                    S.compare(loader.generator.get_state(),row['loader_generators'][split],exact=True)
                S.restore_rng_modes(model,row);state['replay_seconds']+=time.monotonic()-replay_start
            else:
                seed_everything(101);save(store,model,opt,scaler,state,spec,loaders)
            while True:
                if state['step']==1000000 and state['validated_checks']==50:
                    state['phase']='complete';save(store,model,opt,scaler,state,spec,loaders)
                    finalize(run,store,state,spec);return
                if R.stopped():
                    save(store,model,opt,scaler,state,spec,loaders);raise SystemExit(75)
                if state['validated_checks']<state['step']//20000:
                    state['phase']='validation_pending';save(store,model,opt,scaler,state,spec,loaders)
                    enforce_health(run,state)
                    metric=validate(model,val_iter,device,1280000)
                    if metric is None:raise SystemExit(75)  # Preserve the pre-validation cursor/state.
                    enforce_health(run,state,validation=metric['physical_counts'])
                    check=state['validated_checks']+1
                    metric=P.hashed(dict(metric,check=check,step=state['step'],task=TASK,
                        production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256']))
                    if metric['accuracy']>state['best_accuracy']:
                        relative=f'selected/check_{check:02d}.pt';path=P.owned(run,relative)
                        atomic_torch_save(dict(model=S.cpu_copy(model.state_dict()),task=TASK,
                            deployment=deployment(),source_sha256=spec['source_sha256'],
                            production_sha256=spec['content_hash'],validation=metric,
                            inference_state=dict(native_amp=False,trimmers={n:m._counter for n,m in model.named_modules()
                                                                           if hasattr(m,'_counter')})),path)
                        P.sync_directory(path.parent)
                        state.update(best_accuracy=metric['accuracy'],best_check=check,best_file=relative,
                                     best_checkpoint_sha256=P.sha(path))
                    path=run/f'validation/check_{check:02d}.json'
                    if path.exists():raise ValueError('Unreconciled validation record; refuse overwrite')
                    P.write(path,metric)
                    state['checks'].append(dict(file=path.relative_to(run).as_posix(),sha256=P.sha(path)))
                    state['validated_checks']=check;state['validation_seconds']+=metric['seconds'];state['phase']='train'
                    state['physical_validation']=add_counts(state['physical_validation'],metric['physical_counts'])
                    save(store,model,opt,scaler,state,spec,loaders)
                    R.log('validation_committed',check=check,step=state['step'],accuracy=metric['accuracy'])
                    continue
                state['phase']='train';start=time.monotonic()
                values,truth=R.tensors(next(train_iter),device)
                if len(truth)!=512:raise ValueError('Incomplete training batch')
                result=R.step(model,opt,scaler,values,truth,state['step'])
                state['physical_train']=add_counts(state['physical_train'],result['physical_counts'])
                state['step']+=1;state['amp_skipped_steps']+=result['skipped']
                state['successful_updates']=state['step']-state['amp_skipped_steps']
                state['train_seconds']+=time.monotonic()-start
                if state['step']%100==0:
                    R.log('training',task=TASK,step=state['step'],loss=result['loss'],
                        successful_updates=state['successful_updates'],amp_skipped_steps=state['amp_skipped_steps'],
                        learning_rate=result['learning_rate'],scale=result['scale'],validated_checks=state['validated_checks'],
                        jets_per_second=state['step']*512/max(state['train_seconds'],1e-9))
                if state['step']%1000==0:
                    if state['amp_skipped_steps']>POLICY['max_skip_fraction']*state['step']:raise ValueError('Excessive AMP skips')
                    save(store,model,opt,scaler,state,spec,loaders)
                    if result['diagnostics']:R.log('frames',step=state['step'],stages=result['diagnostics'])
        finally:
            for loader in loaders.values():shutdown_loader(loader)

def audit_training(output,spec):
    run=P.run_directory(output);done=P.checked(run/'training_complete.json')
    if done.get('complete') is not True or done.get('task')!=TASK or done.get('production_sha256')!=spec['content_hash']:
        raise ValueError('Wrong training completion authority')
    store=CheckpointStore(run,spec['content_hash']);row=store.load();state=row['state']
    if done['state']!=state or P.sha(store.pointer)!=done['restart_index_sha256']:
        raise ValueError('Completion/restart state differs')
    checks=verify_history(run,state,spec,complete=True)
    model,opt,scaler=R.fresh('frames',torch.device('cpu'))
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
    model.load_state_dict(selected['model'],strict=True)
    if R.parameter_digest(model)!=selected['validation']['model_state_sha256']:
        raise ValueError('Selected whole-model state differs from accuracy-selected validation state')
    inference=selected.get('inference_state',{})
    if (inference.get('native_amp') is not False or
            set(inference.get('trimmers',{}))!={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            or any(type(v) is not int or v<0 for v in inference['trimmers'].values())):
        raise ValueError('Missing selected native inference/trimming state')
    if not R.finite_state(model.state_dict()):raise ValueError('Nonfinite selected state')
    return done,checks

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
    scores=[];labels=[];physical=empty_counts()
    for i,record in enumerate(records):
        side=P.checked(Path(directory)/f'file_{i:02d}.json');path=Path(directory)/f'file_{i:02d}.npz'
        expected=dict(contract,file=record)
        if side['contract']!=expected or side['sha256']!=P.sha(path):raise ValueError('Evaluation chunk identity changed')
        counts=add_counts(empty_counts(),side['physical_counts'])
        if counts['jets']!=record['num_entries']:raise ValueError('Evaluation physical population changed')
        physical=add_counts(physical,counts)
        with np.load(path,allow_pickle=False) as saved:
            a,y=saved['logits'],saved['labels']
            if (a.shape!=(record['num_entries'],10) or a.dtype!=np.float32 or y.shape!=(len(a),)
                    or y.dtype!=np.int64 or not np.isfinite(a).all() or np.any(y<0) or np.any(y>=10)):
                raise ValueError('Invalid evaluation predictions')
            scores.append(a);labels.append(y)
    a,y=np.concatenate(scores),np.concatenate(labels)
    if len(y)!=5000000 or not np.array_equal(np.bincount(y,minlength=10),np.full(10,500000)):
        raise ValueError('Need the complete balanced 5M validation population')
    if not supported(physical):
        P.write(Path(directory).parent/'health_failure.json',P.hashed(dict(reason='full_validation_unsupported_noncausal_ceiling',
            physical_counts=physical,contract=contract,ceiling=POLICY['max_unsupported_fraction'],requires_new_review=True)))
        raise ValueError('Full validation unsupported noncausal population exceeds 0.1%; data/physics review required')
    return dict(classification_metrics(a,y,rejection=True),physical_counts=physical)

def evaluate(output,spec,device):
    done,_=audit_training(output,spec);run=P.run_directory(output);directory=run/'full_validation'
    with P.file_lock(directory/'.evaluation.lock',blocking=False):
        model=R.fresh('frames',device)[0]
        selected=trusted_load(run/'best_model_val.pt')
        model.load_state_dict(selected['model'],strict=True);model.eval()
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
                    scores=[];labels=[];physical=empty_counts()
                    for batch in finite_validation_loader(spec['inventory'],record):
                        if R.stopped():raise SystemExit(75)
                        xs,y=R.tensors(batch,device);R.input_health(xs,y)
                        with count_scope() as counters:pred=model(*xs).float()
                        physical=add_counts(physical,counts_from(counters,len(y)))
                        if not bool(pred.isfinite().all()):raise ValueError('Nonfinite evaluation')
                        scores.append(pred.cpu().numpy());labels.append(y.cpu().numpy())
                    a,y=np.concatenate(scores),np.concatenate(labels)
                    if len(y)!=record['num_entries']:raise ValueError('Incomplete finite validation file')
                    P.check_storage(P.load_launch(output),production=True)
                    atomic_predictions(path,a,y)
                    P.write(side,P.hashed(dict(contract=dict(contract,file=record),sha256=P.sha(path),physical_counts=physical)))
                R.log('full_validation_file',completed=i+1,total=50)
        metrics=evaluation_metrics(directory,records,contract)
        P.write(directory/'metrics.json',P.hashed(dict(contract=contract,metrics=metrics,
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
    observed=evaluation_metrics(run/'full_validation',records,contract)
    if saved['metrics']!=observed:raise ValueError('Stored metrics disagree with predictions')
    from .status import allocated_cost
    result=P.hashed(dict(complete=True,task=TASK,parameters=COUNTS['frames'],
        production_sha256=spec['content_hash'],launch_sha256=spec['launch_sha256'],
        selected_check=done['state']['best_check'],training=done['state'],checks=checks,
        deployment=deployment(),parameter_inventory=spec['model_inventories']['frames'],
        runtime=spec['runtime'],storage=dict(observed_output_bytes=P.used_bytes(output),
            observed_run_bytes=P.used_bytes(run),owned_remaining=P.check_storage(P.load_launch(output),production=True),
            note='Observed post-evaluation size, not a continuously sampled filesystem high-water mark.'),
        metrics=observed,allocated_cost=allocated_cost(output),independent_test=False,comparison='unavailable',
        note='Candidate-only, seed 101; full validation overlaps selection. No matched-control or independent-test claim.'))
    directory=Path(output)/'production/reports';P.write(directory/'frames_report.json',result)
    lines=['# State-adaptive physical reference frames on full LW State-EV','',result['note'],'',
        f"Parameters: {COUNTS['frames']:,}; selected check: {result['selected_check']}; accuracy: {100*observed['accuracy']:.4f}%.",
        '', 'Comparison unavailable; no donor result was guessed.', '',
        'Raw class-wise rejection counts/intervals and complete learning history are in frames_report.json.',
        'Training timers exclude queue/startup/replay and some checkpoint overhead; they are not total allocated GPU-hours.','']
    lines+=['## Training-time validation','','Check | Attempt | Accuracy','--- | ---: | ---:']
    lines += [f"{r['check']} | {r['step']:,} | {100*r['accuracy']:.4f}%" for r in checks]
    lines+=['','Full validation accuracy is distinct from the selection curve above.',
            'Class-wise rejection includes undefined zero-survivor cases and conditional counting intervals in the JSON.',
            'Allocated GPU-hours (including benchmark/retries): '+str(result['allocated_cost']['gpu_hours']),
            '', 'Architecture, source/evidence hashes, parameter inventory, runtime and owned storage are in the JSON.','']
    directory.mkdir(parents=True,exist_ok=True);(directory/'frames_report.md').write_text('\n'.join(lines),encoding='utf-8')
    return result
