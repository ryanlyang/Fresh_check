"""Full 1M-update CE training, transactional selection and resumable 5M eval."""
from contextlib import ExitStack
import copy
import math
from pathlib import Path
import time
import numpy as np
import torch
from . import protocol as P, runtime as R
from .config import POLICY, recipe, COUNTS
from part_ev_fullscale.checkpoint import atomic_torch_save, trusted_load, capture_rank_state, restore_rank_state
from part_ev_fullscale.optimizer import optimizer_metadata
from part_ev_fullscale.data import build_loader, shutdown_loader
from part_ev_screen.data import finite_validation_loader
from part_ev_screen.precision import model_precision
from .precision import audit_precision
from scripts.run_part_ev_screen import atomic_npz
from .metrics import classification_metrics


def expected_runtime(spec):
    return dict(spec['runtime'],campaign_sha256=spec['content_hash'])


def verify_runtime(spec,gpu):
    if gpu!=spec['runtime']['gpu']: raise ValueError('GPU identity differs from admitted timing')


def initial_state(arm):
    return dict(task=P.task(arm),step=0,validated_checks=0,best_accuracy=-1.,best_check=None,
        best_file=None,best_checkpoint_sha256=None,amp_skipped_steps=0,train_seconds=0.,validation_seconds=0.)


def save(path,base,opt,scaler,state,spec,rank,world):
    from .restart import cpu_copy
    state['successful_updates']=state['step']-state['amp_skipped_steps']
    state['train_batches_consumed']=state['step']
    state['validation_batches_consumed']=state['validated_checks']*(recipe()['validation_events_per_epoch']//512)
    state['restart_schema']='complete_native_rng_cursor_ranger_v1'
    ids=R.gather((R.parameter_digest(base),scaler.get_scale(),opt.step_counter,state['step']),world)
    if len(set(ids))!=1: raise ValueError('Checkpoint replicas diverged')
    ranks=R.gather(capture_rank_state(base),world)
    def commit():
        payload=cpu_copy(dict(schema=P.SCHEMA,campaign_sha256=spec['content_hash'],
        runtime=expected_runtime(spec),model=base.state_dict(),optimizer=opt.state_dict(),
        scaler=scaler.state_dict(),state=copy.deepcopy(state),rank_states=ranks))
        if not R.finite_state((payload['model'],payload['optimizer'],payload['scaler'])):
            raise FloatingPointError('Nonfinite checkpoint not committed')
        atomic_torch_save(payload,path)
    R.root_call(commit,rank,world)


def restore(path,base,opt,scaler,spec,arm,rank,world):
    row=trusted_load(path);state=row['state'];steps=recipe()['steps_per_epoch']
    if (row.get('schema')!=P.SCHEMA or row.get('campaign_sha256')!=spec['content_hash']
            or row['runtime']!=expected_runtime(spec) or state['task']!=P.task(arm)
            or len(row['rank_states'])!=world or not 0<=state['step']<=recipe()['total_steps']
            or not 0<=state['validated_checks']<=state['step']//steps
            or state['step']//steps-state['validated_checks']>1
            or (state['best_check'] is not None and state['best_file']!=f"selected/check_{state['best_check']:02d}.pt")):
        raise ValueError('Wrong/incomplete restart identity or cursor')
    if (any(type(state[k]) is not int for k in ('step','validated_checks','amp_skipped_steps'))
            or not 0<=state['amp_skipped_steps']<=state['step']
            or any(not math.isfinite(state[k]) or state[k]<0 for k in ('train_seconds','validation_seconds'))
            or (state['validated_checks']==0 and (state['best_check'] is not None or state['best_file'] is not None))
            or (state['validated_checks']>0 and (type(state['best_check']) is not int
                or not 1<=state['best_check']<=state['validated_checks'] or not 0<=state['best_accuracy']<=1))
            or not R.finite_state((row['model'],row['optimizer'],row['scaler']))):
        raise ValueError('Invalid/nonfinite training checkpoint state')
    if (state.get('successful_updates')!=state['step']-state['amp_skipped_steps']
            or state.get('train_batches_consumed')!=state['step']
            or state.get('validation_batches_consumed')!=state['validated_checks']*(recipe()['validation_events_per_epoch']//512)
            or state.get('restart_schema')!='complete_native_rng_cursor_ranger_v1'):
        raise ValueError('Incomplete update/cursor checkpoint provenance')
    if state['best_check'] is not None:
        selected=Path(path).parent/state['best_file']
        if not selected.is_file() or P.sha(selected)!=state['best_checkpoint_sha256']:
            raise ValueError('Restart-selected checkpoint missing/changed')
    elif state['best_checkpoint_sha256'] is not None:
        raise ValueError('Selected hash without a selected check')
    from .restart import validate_rank_state
    validate_rank_state(base,row['rank_states'][rank],
        cuda_state_bytes=spec['runtime'].get('gpu',{}).get('cuda_rng_state_bytes'))
    base.load_state_dict(row['model'],strict=True);opt.load_state_dict(row['optimizer'])
    scaler.load_state_dict(row['scaler'])
    if opt.step_counter!=state['successful_updates']%6 or not math.isfinite(scaler.get_scale()) or scaler.get_scale()<=0:
        raise ValueError('Optimizer/scaler progress differs from committed successful updates')
    from .restart import compare
    compare(base.state_dict(),row['model'],exact=True)
    compare(opt.state_dict(),row['optimizer'],exact=True)
    compare(scaler.state_dict(),row['scaler'],exact=True)
    return copy.deepcopy(state),row['rank_states'][rank]


def validate(base,iterator,device,rank,world,events,*,audit=False):
    if events<=0 or events%512: raise ValueError('Complete validation batches required')
    base.eval();scores=[];truths=[];precision=None;start=time.monotonic()
    for offset in range(0,events//512,100):
        if R.stopping(device,world): return None
        def chunk():
            nonlocal precision
            with torch.no_grad(),model_precision(base,device,training=False):
                for i in range(offset,min(offset+100,events//512)):
                    values,y=R.tensors(next(iterator),device)
                    with (audit_precision(base,expected_dtype=torch.float32) if audit and i==0 else ExitStack()) as observed:
                        pred=base(*values).float()
                    if len(y)!=512 or not torch.isfinite(pred).all(): raise ValueError('Invalid FP32 validation')
                    if audit and i==0: precision=observed
                    scores.append(pred.cpu().numpy());truths.append(y.cpu().numpy())
        R.root_call(chunk,rank,world)
    def finish():
        start_metrics=time.monotonic();logits,y=np.concatenate(scores),np.concatenate(truths)
        result=classification_metrics(logits,y)
        result.update(seconds=time.monotonic()-start,metric_seconds=time.monotonic()-start_metrics)
        if audit: result['precision']=precision
        return result
    return R.root_call(finish,rank,world)


def audit_training(output,spec,arm):
    if P.checked(Path(output)/'production/campaign.json')!=spec:raise ValueError('Production campaign copy differs')
    from part_ev_state_fullscale.reporting import validate_training
    from part_ev_message_study.controls import runtime_identity
    result=validate_training(Path(output)/'production',spec,P.task(arm),runtime_identity(expected_runtime(spec)))
    state=result['training']
    if (state.get('successful_updates')!=state['step']-state['amp_skipped_steps']
            or state.get('train_batches_consumed')!=state['step']
            or state.get('validation_batches_consumed')!=125000):
        raise ValueError('Incomplete training exposure/cursor accounting')
    for check in result['validation_checks']:
        if check.get('campaign_sha256')!=spec['content_hash'] or check.get('task')!=P.task(arm):
            raise ValueError('Validation task/campaign provenance changed')
    if not 0<=state['amp_skipped_steps']<.05*state['step']: raise ValueError('Excessive/invalid AMP skips')
    if any(not math.isfinite(state[k]) or state[k]<0 for k in ('train_seconds','validation_seconds')):
        raise ValueError('Invalid timing')
    saved=trusted_load(P.run_directory(output,arm)/'best_model_val.pt')
    if not R.finite_state(saved['model']):raise ValueError('Selected weights contain nonfinite state')
    from .model import deployment
    if saved.get('deployment')!=deployment(arm) or saved.get('source_sha256')!=spec['source_sha256']:
        raise ValueError('Whole-model deployment metadata changed/missing')
    return result


def verify_completion(run,state,spec,arm):
    """Audit committed checks/selection before publishing a completion marker."""
    contract=recipe();paths=sorted((run/'validation').glob('check_*.json'))
    if (state['step']!=contract['total_steps'] or state['validated_checks']!=contract['epochs']
            or len(paths)!=contract['epochs']):raise ValueError('Incomplete full training/validation budget')
    checks=[P.read(path) for path in paths]
    for i,row in enumerate(checks,1):
        if (row.get('check')!=i or row.get('step')!=i*contract['steps_per_epoch']
                or row.get('events')!=contract['validation_events_per_epoch']
                or row.get('task')!=P.task(arm) or row.get('campaign_sha256')!=spec['content_hash']
                or not math.isfinite(row['accuracy']) or not 0<=row['accuracy']<=1):
            raise ValueError('Invalid committed validation history')
    best=max(checks,key=lambda row:row['accuracy'])
    if state['best_check']!=best['check'] or state['best_accuracy']!=best['accuracy']:
        raise ValueError('Selection is not the first maximum accuracy')
    selected=run/state['best_file']
    if P.sha(selected)!=state['best_checkpoint_sha256']:raise ValueError('Selected weights changed')
    saved=trusted_load(selected)
    from .model import deployment
    if (saved['validation']!=best or saved['runtime']!=expected_runtime(spec)
            or saved['task']!=P.task(arm) or saved.get('deployment')!=deployment(arm)
            or saved.get('source_sha256')!=spec['source_sha256'] or not R.finite_state(saved['model'])):
        raise ValueError('Selected model/validation/deployment provenance changed')


def train(output,spec,arm,device,rank,world):
    if arm=='control' and spec['control_mode']=='reuse':raise ValueError('Reused control is read-only')
    run=P.run_directory(output,arm)
    with ExitStack() as guard:
        R.root_call(lambda:guard.enter_context(P.file_lock(run/'.training.lock',blocking=False)) and None,rank,world)
        if R.root_call(lambda:(run/'training_complete.json').exists(),rank,world):
            R.root_call(lambda:audit_training(output,spec,arm),rank,world);return
        base,model,opt,scaler=R.fresh(arm,device,world)
        def metadata():
            row=optimizer_metadata(base,opt);path=run/'optimizer.json'
            if path.exists() and P.read(path)!=row: raise ValueError('Optimizer contract changed')
            if not path.exists(): P.write(path,row)
        R.root_call(metadata,rank,world)
        state,rng=initial_state(arm),None;last=run/'last.pt'
        if R.root_call(last.exists,rank,world):
            state,rng=R.all_call(lambda:restore(last,base,opt,scaler,spec,arm,rank,world),world)
        resources=spec['resources'];train_loader=val_loader=None
        try:
            train_loader,_=R.all_call(lambda:build_loader('train',spec['inventory'],resources['local_batch'],
                rank=rank,world_size=world,workers=resources['workers'],seed=101),world)
            iterator=iter(train_loader)
            def val_setup():
                nonlocal val_loader
                val_loader,_=build_loader('val',spec['inventory'],512,workers=2,seed=101)
            R.root_call(val_setup,rank,world)
            val_iterator=iter(val_loader) if rank==0 else None
            if rng is not None:
                R.replay(iterator,state['step'],device,rank,world)
                R.replay(val_iterator,state['validation_batches_consumed'],device,rank,world,root_only=True)
                restore_rank_state(base,rng)
            else: R.seed_everything(101+rank)
            while True:
                if R.stopping(device,world):
                    save(last,base,opt,scaler,state,spec,rank,world);raise SystemExit(75)
                if state['validated_checks']<state['step']//recipe()['steps_per_epoch']:
                    save(last,base,opt,scaler,state,spec,rank,world)
                    metric=validate(base,val_iterator,device,rank,world,recipe()['validation_events_per_epoch'])
                    if metric is None: raise SystemExit(75)
                    state['validated_checks']+=1;state['validation_seconds']+=metric['seconds']
                    metric.update(check=state['validated_checks'],step=state['step'],task=P.task(arm),
                                  campaign_sha256=spec['content_hash'])
                    if metric['accuracy']>state['best_accuracy']:
                        state.update(best_accuracy=metric['accuracy'],best_check=metric['check'],
                                     best_file=f"selected/check_{metric['check']:02d}.pt")
                        def write_selected():
                            from .model import deployment
                            path=run/state['best_file']
                            atomic_torch_save(dict(model=base.state_dict(),task=P.task(arm),
                                deployment=deployment(arm),source_sha256=spec['source_sha256'],
                                runtime=expected_runtime(spec),campaign_sha256=spec['content_hash'],
                                validation=metric),path)
                            return P.sha(path)
                        state['best_checkpoint_sha256']=R.root_call(write_selected,rank,world)
                    R.root_call(lambda:P.write(run/'validation'/f"check_{metric['check']:02d}.json",metric),rank,world)
                    save(last,base,opt,scaler,state,spec,rank,world)
                    if rank==0: R.log('validation',**metric)
                if state['step']==recipe()['total_steps']:
                    def finish():
                        verify_completion(run,state,spec,arm)
                        if P.sha(run/state['best_file'])!=state['best_checkpoint_sha256']:
                            raise ValueError('Selected candidate changed before completion')
                        selected=trusted_load(run/state['best_file'])
                        atomic_torch_save(selected,run/'best_model_val.pt')
                        P.write(run/'training_complete.json',dict(state,campaign_sha256=spec['content_hash'],
                            runtime=expected_runtime(spec),best_checkpoint_sha256=P.sha(run/'best_model_val.pt')))
                        audit_training(output,spec,arm)
                    R.root_call(finish,rank,world);return
                start=time.monotonic()
                batch=R.all_call(lambda:next(iterator),world);values,truth=R.tensors(batch,device)
                if len(truth)!=spec['resources']['local_batch']:raise ValueError('Incomplete training batch')
                result=R.step(base,model,opt,scaler,values,truth,state['step'],world)
                state['step']+=1;state['amp_skipped_steps']+=result['skipped']
                state['train_seconds']+=time.monotonic()-start
                if rank==0 and state['step']%100==0:
                    R.log('training',task=P.task(arm),step=state['step'],loss=result['loss'],
                        global_jets_per_second=state['step']*512/state['train_seconds'],
                        amp_skipped_steps=state['amp_skipped_steps'])
                if state['step']%1000==0:
                    if state['amp_skipped_steps']>=.05*state['step']: raise ValueError('Excessive AMP skips')
                    save(last,base,opt,scaler,state,spec,rank,world)
                    if result['mechanism']:R.log('mechanism',task=P.task(arm),step=state['step'],**result['mechanism'])
        finally:
            if train_loader is not None: shutdown_loader(train_loader)
            if val_loader is not None: shutdown_loader(val_loader)


def evaluate(output,spec,arm,device):
    if arm=='control' and spec['control_mode']=='reuse':raise ValueError('Reused control is read-only')
    run=P.run_directory(output,arm);trained=audit_training(output,spec,arm)
    checksum=trained['checkpoint_sha256'];directory=run/'full_validation'
    with P.file_lock(directory/'.evaluation.lock',blocking=False):
        selection_path=Path(output)/'production/selection/locked_checkpoints.json'
        with P.file_lock(selection_path.parent/'.selection.lock'):
            selection=P.read(selection_path) if selection_path.exists() else dict(campaign_sha256=spec['content_hash'],checkpoints=[])
            if selection['campaign_sha256']!=spec['content_hash']: raise ValueError('Selection campaign changed')
            entry=dict(task=P.task(arm),checkpoint=str((run/'best_model_val.pt').resolve()),sha256=checksum)
            old=[e for e in selection['checkpoints'] if e['task']==P.task(arm)]
            if old and old!=[entry]: raise ValueError('Selection changed')
            if not old: selection['checkpoints'].append(entry);P.write(selection_path,selection)
        base,_,_,_=R.fresh(arm,device,1,training_world=spec['resources']['gpus'])
        base.load_state_dict(trusted_load(run/'best_model_val.pt')['model'],strict=True);base.eval()
        for module in base.modules():
            if hasattr(module,'_counter'): module._counter=5
        predictions=[];labels=[];records=[];pts=[];multiplicities=[]
        for i,record in enumerate(sorted(spec['inventory']['splits']['val']['files'],key=lambda r:r['name'])):
            if R.stopped(): raise SystemExit(75)
            path=directory/f'file_{i:03d}.npz';sidecar=path.with_suffix('.json')
            contract=dict(campaign_sha256=spec['content_hash'],checkpoint_sha256=checksum,file=record,
                          entry_start=0,entry_stop=record['num_entries'])
            if sidecar.exists():
                saved=P.read(sidecar)
                if not path.is_file() or saved['contract']!=contract or saved['sha256']!=P.sha(path):
                    raise ValueError('Committed prediction changed/missing')
            else:
                scores=[];truths=[];file_pts=[];file_multiplicities=[]
                with torch.no_grad(),model_precision(base,device,training=False):
                    for batch in finite_validation_loader(spec['inventory'],record):
                        if R.stopped(): raise SystemExit(75)
                        values,y=R.tensors(batch,device)
                        from .evaluation import event_slices
                        pt,multiplicity=event_slices(values)
                        pred=base(*values).float().cpu().numpy()
                        if not np.isfinite(pred).all(): raise ValueError('Nonfinite FP32 predictions')
                        scores.append(pred);truths.append(y.cpu().numpy())
                        file_pts.append(pt);file_multiplicities.append(multiplicity)
                logits,y=np.concatenate(scores),np.concatenate(truths)
                if len(y)!=record['num_entries']: raise ValueError('Incomplete evaluation file')
                atomic_npz(path,logits=logits,labels=y,jet_pt=np.concatenate(file_pts),multiplicity=np.concatenate(file_multiplicities))
                P.write(sidecar,dict(contract=contract,sha256=P.sha(path)))
            with np.load(path,allow_pickle=False) as saved:
                logits,y=saved['logits'],saved['labels']
                if (logits.shape!=(record['num_entries'],10) or y.shape!=(record['num_entries'],)
                        or not np.issubdtype(y.dtype,np.integer) or not np.isfinite(logits).all()
                        or np.any(y<0) or np.any(y>=10)): raise ValueError('Invalid cached predictions')
                predictions.append(logits);labels.append(y)
                pts.append(saved['jet_pt']);multiplicities.append(saved['multiplicity'])
            records.append(P.read(sidecar));R.log('full_validation_file',arm=arm,completed=i+1,total=50)
        logits,y=np.concatenate(predictions),np.concatenate(labels)
        if len(y)!=5_000_000 or not np.array_equal(np.bincount(y,minlength=10),np.full(10,500000)):
            raise ValueError('Expected full balanced 5M validation')
        metrics=classification_metrics(logits,y,rejection=True)
        from .evaluation import sliced_accuracy
        slices=sliced_accuracy(logits,y,np.concatenate(pts),np.concatenate(multiplicities))
        P.write(directory/'metrics.json',dict(task=P.task(arm),campaign_sha256=spec['content_hash'],
            checkpoint_sha256=checksum,identity_manifest=records,metrics=metrics,slice_metrics=slices))


def report(output,spec):
    from part_ev_message_study.controls import validate_evaluation
    from .status import allocated_cost
    models=[];common_labels=None
    for arm in COUNTS:
        if arm=='control' and spec['control_mode']=='reuse':
            from .control import audit
            audited,labels=audit(spec['control_reuse']['run'],spec['native_identity'],recompute=True)
            if audited!=spec['control_reuse']:raise ValueError('Reused control changed before report')
            row=audited['result']
        else:
            trained=audit_training(output,spec,arm)
            row,labels=validate_evaluation(Path(output)/'production',spec,P.task(arm),trained,recompute=classification_metrics)
        if common_labels is not None and not np.array_equal(common_labels,labels):
            raise ValueError('Paired evaluation labels/order differ')
        common_labels=labels
        models.append(row)
    delta=100*(models[1]['metrics']['accuracy']-models[0]['metrics']['accuracy'])
    from .evaluation import paired_accuracy
    result=P.hashed(dict(complete=True,launch_sha256=spec['launch_sha256'],campaign_sha256=spec['content_hash'],
        models=models,accuracy_delta_pp=delta,independent_test=False,platform=spec['platform'],
        benchmark_sha256=spec['benchmark_sha256'],reused_controls=spec['control_mode']=='reuse',
        control_reference=spec['control_reuse'],
        benchmark_costs=P.checked(Path(output)/'benchmark.json')['models'],
        scheduler_allocations=allocated_cost(output),
        paired_accuracy=paired_accuracy(P.run_directory(output,'control'),P.run_directory(output,'decay')),
        note='Single seed; full validation overlaps selection. Compare only within this platform.'))
    directory=Path(output)/'production/reports'
    P.write(directory/'decay_report.json',result)
    lines=['# Explicit decay hypotheses versus matched LW State-EV','',result['note'],'',
        '| Model | Parameters | Accuracy (%) | Macro OVO AUC | Check |','|---|---:|---:|---:|---:|']
    for arm,row in zip(COUNTS,models):
        m=row['metrics'];lines.append(f"| {arm} | {COUNTS[arm]:,} | {100*m['accuracy']:.4f} | {m['macro_auc_ovo']:.6f} | {row['best_check']} |")
    lines+=['',f'Decay hypotheses minus control: {delta:+.4f} percentage points.','',
        f"Control policy: {spec['control_mode']}; no independent-test or multi-seed claim. Raw rejection counts and benchmark evidence are in JSON.",'',
        '## Training-time learning curves','',
        '| Check | Control accuracy (%) | Decay hypotheses accuracy (%) | Delta (pp) |','|---:|---:|---:|---:|']
    for a,b in zip(models[0]['validation_checks'],models[1]['validation_checks']):
        lines.append(f"| {a['check']} | {100*a['accuracy']:.4f} | {100*b['accuracy']:.4f} | {100*(b['accuracy']-a['accuracy']):+.4f} |")
    lines+=['','## QCD rejection','',
        'ZB means zero accepted QCD events, not an infinite-precision estimate. Counts are retained in JSON.','',
        '| Signal / efficiency | Control | Decay hypotheses | Change (%) |','|---|---:|---:|---:|']
    for signal,targets in models[0]['metrics']['qcd_rejection'].items():
        for target,entry in targets.items():
            a=entry['rejection'];b=models[1]['metrics']['qcd_rejection'][signal][target]['rejection']
            left='ZB' if a is None else f'{a:.2f}';right='ZB' if b is None else f'{b:.2f}'
            change='--' if a is None or b is None or a<=0 else f'{100*(b/a-1):+.2f}'
            lines.append(f'| {signal} / {100*float(target):g}% | {left} | {right} | {change} |')
    lines+=['','## Recorded cost','',
        '| Model | Train loop (h) | Validation (h) | Train-loop GPU h | AMP skips | Peak allocated GiB |',
        '|---|---:|---:|---:|---:|---:|']
    for arm,row in zip(COUNTS,models):
        t=row['training'];b=next(m for m in result['benchmark_costs'] if m['arm']==arm)
        peak=max(g['peak_allocated'] for g in b['gpus'])/2**30
        h=t['train_seconds']/3600
        lines.append(f"| {arm} | {h:.2f} | {t['validation_seconds']/3600:.2f} | {h*spec['resources']['gpus']:.2f} | {t['amp_skipped_steps']} | {peak:.2f} |")
    diagnostics=next(m for m in result['benchmark_costs'] if m['arm']=='decay')['diagnostics']
    mechanism=diagnostics['summary']
    lines+=['','## Bounded benchmark mechanism diagnostics','',
        f"Correction RMS: {mechanism['correction_rms']:.6g}; assignment entropy/log(8): {mechanism['assignment_entropy']:.6g}.",
        f"Maximum conservation error as fraction of its frozen bound: {mechanism['conservation_bound_fraction']:.6g}.",
        f"Two-query non-null means (pair, nested, two-pair): {mechanism['nonnull_mean']}.",
        'These are a disposable fixed-fixture benchmark, not truth assignments or independently trained ablations.']
    lines+=['',
        'Timers exclude queue/replay/startup and some checkpoint/diagnostic overhead; these are not total allocated GPU-hours.',
        'True allocated GPU-hours require scheduler elapsed time multiplied by the allocation GPU count.',
        'Bounded profiles report visible operator FLOPs at 17 particles and 2 events (2 FLOPs/MAC); they are not total model or corpus-training FLOPs.',
        'Reused controls, when present, are authenticated one-GH200/native-BN runs; historical SyncBN numbers are not substituted.',
        'JSON contains separate QCD counting and signal-threshold intervals, not a joint or seed-uncertainty estimate.',
        'Paired correctness counts and frozen pT/multiplicity slice tables are retained; shared events are not independent model samples.',
        'The candidate uses FP32 neural inference with FP64 physical reductions/geometry, not entirely FP32 arithmetic.',
        'Soft hypothesis masses are not calibrated truth-prong probabilities. A structural claim needs the separately reviewed grouping-only control.','']
    cost=result['scheduler_allocations']
    if cost['gpu_hours'] is not None:
        lines.append(f"Recorded campaign GPU allocations (benchmark, training, evaluation and retries): {cost['gpu_hours']:.2f} GPU-hours.")
    else:lines.append('Complete scheduler GPU-hour accounting unavailable; no total is inferred from throughput.')
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'decay_report.md').write_text('\n'.join(lines),encoding='utf-8')
    return result


