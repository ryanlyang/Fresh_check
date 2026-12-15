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
from .retention import CheckpointStore
from .metrics import classification_metrics

def initial_state():
    return dict(step=0,successful_updates=0,amp_skipped_steps=0,validated_checks=0,
        train_batches_consumed=0,validation_batches_consumed=0,phase='train',checks=[],
        best_accuracy=-1.,best_check=None,best_file=None,best_checkpoint_sha256=None,
        train_seconds=0.,validation_seconds=0.,replay_seconds=0.,last_health=None)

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
        for log in (Path(output)/'logs').glob('evlatentforest_tigris_train*.out'):
            for line in log.read_text(encoding='utf-8',errors='replace').splitlines():
                if not line.startswith('{'):continue
                try:row=json.loads(line)
                except json.JSONDecodeError:continue
                if row.get('stage')=='training' and type(row.get('step')) is int:observed=max(observed,row['step'])
        rows.append(dict(job=job,committed_attempt=state['step'],train_replay_target_batches=state['train_batches_consumed'],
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
    result.update(seconds=time.monotonic()-start,metric_seconds=time.monotonic()-metric_start,
        model_state_sha256=R.parameter_digest(model))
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
                or row.get('source_sha256')!=spec['source_sha256'] or row.get('science_sha256')!=spec['science_sha256']
                or not re.fullmatch(r'[0-9a-f]{64}',row.get('model_state_sha256',''))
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
        production_sha256=spec['content_hash'],state=state,
        best_checkpoint_sha256=state['best_checkpoint_sha256'],restart_index_sha256=P.sha(store.pointer))))

def train(output,spec,device):
    run=P.run_directory(output);store=CheckpointStore(run,spec['content_hash'])
    with P.file_lock(P.owned(run,'.training.lock'),blocking=False):
        if (run/'training_complete.json').exists():audit_training(output,spec);return
        model,opt,scaler=R.fresh('forest',device);loaders={}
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
                # Reviewed recovery can requeue the finite chain. Already
                # committed earlier segments stop without replaying loaders.
                raise SystemExit(75)
        elif any((run/d).exists() for d in ('restart','selected','validation')):
            raise ValueError('Artifacts without a restart pointer; never reset a partial run')
        if row is None and R.parameter_digest(model)!=spec['initial_parameter_sha256']['forest']:
            raise ValueError('Production must start from authenticated fresh seed-101 initialization')
        try:
            for split in ('train','val'):
                loaders[split],_=build_loader(split,spec['inventory'],512,workers=2,seed=101)
            train_iter,val_iter=iter(loaders['train']),iter(loaders['val'])
            replay_start=time.monotonic()
            if row is not None:
                continuation_record(output,state,spec)
                R.replay(train_iter,state['train_batches_consumed']);R.replay(val_iter,state['validation_batches_consumed'])
                for split,loader in loaders.items():
                    S.compare(loader.generator.get_state(),row['loader_generators'][split],exact=True)
                S.restore_rng_modes(model,row);elapsed=time.monotonic()-replay_start
                state['replay_seconds']+=elapsed;continuation_record(output,state,spec,replay_seconds=elapsed)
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
                    recommendation=spec.get('recommendation',{})
                    required=recommendation.get('validation_commit_seconds',recommendation.get('validation_seconds',0)/50)
                    if time.monotonic()+required>=R.DEADLINE:raise SystemExit(75)
                    metric=validate(model,val_iter,device,1280000)
                    if metric is None:raise SystemExit(75)  # Preserve the pre-validation cursor/state.
                    check=state['validated_checks']+1
                    metric=P.hashed(dict(metric,check=check,step=state['step'],task=TASK,
                        production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256']))
                    if metric['accuracy']>state['best_accuracy']:
                        relative=f'selected/check_{check:02d}.pt';path=P.owned(run,relative)
                        atomic_torch_save(dict(model=S.cpu_copy(model.state_dict()),task=TASK,
                            deployment=deployment(),source_sha256=spec['source_sha256'],
                            production_sha256=spec['content_hash'],validation=metric,
                            inference_state=dict(precision='fp32_with_forest_fp64',trimmers={n:m._counter for n,m in model.named_modules()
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
                state['successful_updates']=state['step']-state['amp_skipped_steps']
                state['train_seconds']+=time.monotonic()-start
                if state['step']%100==0:
                    R.log('training',task=TASK,step=state['step'],loss=result['loss'],
                        successful_updates=state['successful_updates'],amp_skipped_steps=state['amp_skipped_steps'],
                        jets_per_second=state['step']*512/max(state['train_seconds'],1e-9))
                if state['step']%1000==0:
                    if state['amp_skipped_steps']>=.05*state['step']:raise ValueError('Excessive AMP skips')
                    save(store,model,opt,scaler,state,spec,loaders)
                    if result['diagnostics']:R.log('forest',step=state['step'],stages=result['diagnostics'])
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
    model,opt,scaler=R.fresh('forest',torch.device('cpu'))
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
    if R.parameter_digest(model)!=selected['validation']['model_state_sha256']:raise ValueError('Selected model differs from validation-scored state')
    inference=selected.get('inference_state',{})
    if (inference.get('precision')!='fp32_with_forest_fp64' or
            set(inference.get('trimmers',{}))!={n for n,m in model.named_modules() if hasattr(m,'_counter')}
            or any(type(v) is not int or v<0 for v in inference['trimmers'].values())):
        raise ValueError('Missing selected native inference/trimming state')
    if not R.finite_state(model.state_dict()):raise ValueError('Nonfinite selected state')
    return done,checks


def load_selected(model,saved):
    expected=model.state_dict()
    if not R.finite_state(saved) or set(saved)!=set(expected) or any(saved[n].shape!=v.shape or saved[n].dtype!=v.dtype for n,v in expected.items()):
        raise ValueError('Selected whole-model tensor layout/precision differs')
    if hasattr(getattr(model,'mod',None),'latent_forest'):
        model.mod.latent_forest.validate_buffers()
        for name,value in model.mod.latent_forest.named_buffers():
            if not torch.equal(saved['mod.latent_forest.'+name].cpu(),value.detach().cpu()):
                raise ValueError('Selected fixed forest buffer changed: '+name)
    model.load_state_dict(saved,strict=True)

def atomic_predictions(path,logits,labels,*,prepare=None,event=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez(stream,logits=logits.astype(np.float32,copy=False),labels=labels.astype(np.int64,copy=False))
            stream.flush();os.fsync(stream.fileno())
        if prepare is not None:prepare(Path(temp))
        os.replace(temp,path);P.sync_directory(path.parent)
        if event is not None:event('after_prediction_replace')
    finally:
        # A durable chunk intent owns this payload once prepare is supplied.
        # Keep it on failure so recovery can finish without a duplicate chunk.
        if prepare is None and os.path.exists(temp):os.unlink(temp)

def recover_chunk(directory,index,record,contract):
    """Finish an authenticated intent; never overwrite an unknown orphan."""
    directory=Path(directory);stem=f'file_{index:02d}'
    if not 0<=index<50:raise ValueError('Unknown prediction index')
    path=P.owned(directory,stem+'.npz');side=P.owned(directory,stem+'.json')
    pending=P.owned(directory,stem+'.pending.json')
    if pending.exists():
        intent=P.checked(pending)
        if (set(intent)!={'schema','metadata','temporary','content_hash'} or intent['schema']!='forest_prediction_intent_v1'
                or intent['metadata'].get('contract')!=dict(contract,file=record)
                or not re.fullmatch(stem+r'\.npz\.[a-z0-9_]{8}\.tmp',intent['temporary'])):
            raise ValueError('Prediction intent authority changed')
        temporary=P.owned(directory,intent['temporary']);metadata=intent['metadata']
        if not path.exists():
            if not temporary.is_file() or P.sha(temporary)!=metadata['sha256']:raise ValueError('Incomplete or corrupt pending prediction payload')
            os.replace(temporary,path);P.sync_directory(directory)
        elif temporary.exists():raise ValueError('Ambiguous duplicate pending prediction payloads')
        if P.sha(path)!=metadata['sha256']:raise ValueError('Pending prediction hash changed')
        if side.exists():
            if P.checked(side)!=P.hashed(metadata):raise ValueError('Committed/pending prediction identity differs')
        else:P.write(side,P.hashed(metadata))
        # Validate dtype/shape/labels/numerics too, before retiring authority.
        read_chunk(directory,index,record,contract)
        pending.unlink();P.sync_directory(directory)
    if side.exists():return read_chunk(directory,index,record,contract)
    if path.exists():raise ValueError('Unowned prediction orphan without a durable intent; preserve for reviewed reconciliation')
    return None

def publish_chunk(directory,index,record,contract,logits,labels,*,event=None):
    """One payload + durable intent + sidecar, bounded to fifty payload slots."""
    directory=Path(directory);event=event or (lambda _:None)
    if recover_chunk(directory,index,record,contract) is not None:return
    if (logits.shape!=(record['num_entries'],10) or logits.dtype!=np.float32
            or labels.shape!=(record['num_entries'],) or labels.dtype!=np.int64
            or not np.isfinite(logits).all() or np.any(labels<0) or np.any(labels>=10)):
        raise ValueError('Malformed finite prediction publication')
    stem=f'file_{index:02d}';pending=P.owned(directory,stem+'.pending.json')
    def prepare(temporary):
        event('before_prediction_intent')
        metadata=dict(contract=dict(contract,file=record),sha256=P.sha(temporary),events=len(labels),
            logits_shape=list(logits.shape),logits_dtype=str(logits.dtype),labels_dtype=str(labels.dtype))
        P.write(pending,P.hashed(dict(schema='forest_prediction_intent_v1',metadata=metadata,temporary=temporary.name)))
        event('after_prediction_intent')
    atomic_predictions(directory/(stem+'.npz'),logits,labels,prepare=prepare,event=event)
    recover_chunk(directory,index,record,contract)
    event('after_prediction_commit')

def read_chunk(directory,index,record,contract):
    side=P.checked(Path(directory)/f'file_{index:02d}.json');path=Path(directory)/f'file_{index:02d}.npz'
    if (side['contract']!=dict(contract,file=record) or side['sha256']!=P.sha(path) or side.get('events')!=record['num_entries']
            or side.get('logits_shape')!=[record['num_entries'],10] or side.get('logits_dtype')!='float32'
            or side.get('labels_dtype')!='int64'):raise ValueError('Evaluation chunk identity changed')
    with np.load(path,allow_pickle=False) as saved:a,y=saved['logits'],saved['labels']
    if (a.shape!=(record['num_entries'],10) or a.dtype!=np.float32 or y.shape!=(len(a),)
            or y.dtype!=np.int64 or not np.isfinite(a).all() or np.any(y<0) or np.any(y>=10)):
        raise ValueError('Invalid evaluation predictions')
    return a,y

def reclaim_prediction_temporaries(directory):
    directory=Path(directory)
    protected=set()
    for pending in directory.glob('file_*.pending.json'):
        intent=P.checked(pending)
        if not isinstance(intent.get('temporary'),str):raise ValueError('Malformed pending prediction authority')
        protected.add(P.owned(directory,intent['temporary']))
    for path in directory.glob('file_*.tmp'):
        if path in protected:continue
        if not re.fullmatch(r'file_(?:[0-4][0-9])\.npz\.[a-z0-9_]{8}\.tmp',path.name):continue
        if path.is_symlink():raise ValueError('Owned prediction temporary symlink forbidden')
        if path.is_file():P.owned(directory,path.name).unlink()
    if directory.exists():P.sync_directory(directory)

def evaluation_metrics(directory,records,contract):
    scores=[];labels=[]
    for i,record in enumerate(records):
        a,y=read_chunk(directory,i,record,contract);scores.append(a);labels.append(y)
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
    with P.file_lock(P.owned(run,'full_validation/.evaluation.lock'),blocking=False):
        model=R.fresh('forest',device)[0]
        selected=trusted_load(run/'best_model_val.pt')
        load_selected(model,selected['model']);model.eval()
        modules=dict(model.named_modules())
        for name,value in selected['inference_state']['trimmers'].items():modules[name]._counter=value
        records=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])
        if len(records)!=50 or any(r['num_entries']!=100000 for r in records):raise ValueError('Expected fifty validation files')
        contract=dict(task=TASK,production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
            data_contents_sha256=spec['data_contents_sha256'],precision='fp32_with_forest_fp64',checkpoint_sha256=done['best_checkpoint_sha256'])
        # Recovery precedes temporary cleanup, including a crash immediately
        # before/after rename or sidecar publication. No model/data replay.
        for i,record in enumerate(records):
            recovered=recover_chunk(directory,i,record,contract);del recovered
        reclaim_prediction_temporaries(directory)
        with torch.no_grad(),model_precision(model,device,training=False):
            for i,record in enumerate(records):
                if R.stopped():raise SystemExit(75)
                path=directory/f'file_{i:02d}.npz';side=directory/f'file_{i:02d}.json'
                if side.exists():
                    cached=read_chunk(directory,i,record,contract);del cached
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
                    publish_chunk(directory,i,record,contract,a,y)
                R.log('full_validation_file',completed=i+1,total=50)
        reduction=isolated_evaluation_metrics(directory,records,contract)
        P.write(directory/'metrics.json',P.hashed(dict(contract=contract,metrics=reduction['metrics'],reduction=reduction,
            chunk_sidecar_sha256=[P.sha(directory/f'file_{i:02d}.json') for i in range(50)])))

def report(output,spec):
    done,checks=audit_training(output,spec);run=P.run_directory(output)
    saved=P.checked(run/'full_validation/metrics.json')
    records=sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])
    contract=dict(task=TASK,production_sha256=spec['content_hash'],source_sha256=spec['source_sha256'],
        data_contents_sha256=spec['data_contents_sha256'],precision='fp32_with_forest_fp64',checkpoint_sha256=done['best_checkpoint_sha256'])
    if saved['contract']!=contract:raise ValueError('Evaluation report authority changed')
    if saved.get('chunk_sidecar_sha256')!=[P.sha(run/f'full_validation/file_{i:02d}.json') for i in range(50)]:
        raise ValueError('Evaluation sidecar inventory changed')
    reduction=isolated_evaluation_metrics(run/'full_validation',records,contract);observed=reduction['metrics']
    if saved['metrics']!=observed:raise ValueError('Stored metrics disagree with predictions')
    from .status import allocated_cost
    result=P.hashed(dict(complete=True,task=TASK,parameters=COUNTS['forest'],
        production_sha256=spec['content_hash'],launch_sha256=spec['launch_sha256'],
        selected_check=done['state']['best_check'],training=done['state'],checks=checks,
        deployment=deployment(),parameter_inventory=spec['model_inventories']['forest'],
        continuation_history=P.checked(run/'continuations.json') if (run/'continuations.json').exists() else None,
        runtime=spec['runtime'],storage=dict(observed_output_bytes=P.used_bytes(output),
            observed_run_bytes=P.used_bytes(run),owned_remaining=P.check_storage(P.load_launch(output),production=True),
            note='Observed post-evaluation size, not a continuously sampled filesystem high-water mark.'),
        metrics=observed,allocated_cost=allocated_cost(output),independent_test=False,comparison='unavailable',
        note='Candidate-only, seed 101; full validation overlaps selection. No matched-control or independent-test claim.'))
    directory=Path(output)/'production/reports';P.write(directory/'latent_forest_report.json',result)
    lines=['# Latent-forest connectivity on full LW State-EV','',result['note'],'',
        f"Parameters: {COUNTS['forest']:,}; selected check: {result['selected_check']}; accuracy: {100*observed['accuracy']:.4f}%.",
        '', 'No compatible audited GH200 reference is attached to this candidate-only report.', '',
        'Raw class-wise rejection counts/intervals and complete learning history are in latent_forest_report.json.',
        'Training timers exclude queue/startup/replay and some checkpoint overhead; they are not total allocated GPU-hours.','']
    lines+=['## Training-time validation','','Check | Attempt | Accuracy','--- | ---: | ---:']
    lines += [f"{r['check']} | {r['step']:,} | {100*r['accuracy']:.4f}%" for r in checks]
    lines+=['','Full validation accuracy is distinct from the selection curve above.',
            'Class-wise rejection includes undefined zero-survivor cases and conditional counting intervals in the JSON.',
            'Allocated GPU-hours (including benchmark/retries): '+str(result['allocated_cost']['gpu_hours']),
            '', 'Architecture, source/evidence hashes, parameter inventory, runtime and owned storage are in the JSON.','']
    directory.mkdir(parents=True,exist_ok=True);(directory/'latent_forest_report.md').write_text('\n'.join(lines),encoding='utf-8')
    return result
