"""Full 1M-update CE training, transactional selection and resumable 5M eval."""
from contextlib import ExitStack, nullcontext
import copy
import math
from pathlib import Path
import time
import numpy as np
import torch
from part_ev_fullscale.checkpoint import atomic_torch_save, trusted_load, capture_rank_state, restore_rank_state
from part_ev_fullscale.optimizer import optimizer_metadata
from part_ev_fullscale.data import build_loader, shutdown_loader
from part_ev_screen.data import finite_validation_loader
from part_ev_screen.precision import model_precision
from scripts.run_part_ev_screen import atomic_npz


from types import SimpleNamespace


def create(ctx):
    api=SimpleNamespace()
    P,R=ctx.protocol,ctx.runtime
    POLICY,recipe,COUNTS=ctx.config.POLICY,ctx.config.recipe,ctx.config.COUNTS
    audit_precision=ctx.precision.audit_precision
    from part_ev_depth_routing.metrics import classification_metrics

    def expected_runtime(spec):
        return dict(spec['runtime'],campaign_sha256=spec['content_hash'])


    def verify_runtime(spec,gpu):
        if gpu!=spec['runtime']['gpu']: raise ValueError('GPU identity differs from admitted timing')


    def initial_state(arm):
        return dict(task=P.task(arm),step=0,validated_checks=0,best_accuracy=-1.,best_check=None,
            best_file=None,best_checkpoint_sha256=None,amp_skipped_steps=0,train_seconds=0.,validation_seconds=0.)


    def save(path,base,opt,scaler,state,spec,rank,world):
        if not ctx.model.healthy(base):raise ValueError('Degenerate prototype checkpoint not committed')
        pack_snapshot=ctx.restart.pack_snapshot
        state['successful_updates']=state['step']-state['amp_skipped_steps']
        state['train_batches_consumed']=state['step']
        state['validation_batches_consumed']=state['validated_checks']*(recipe()['validation_events_per_epoch']//512)
        state['restart_schema']='complete_native_rng_cursor_ranger_v1'
        ids=R.gather((state['step'],state['validated_checks'],state['amp_skipped_steps']),world)
        if len(set(ids))!=1: raise ValueError('Checkpoint replicas diverged')
        # Transfer each local complete state once, authenticate common model/buffers/
        # Ranger/scaler, then serialize one complete state and this rank's RNG.
        packed=pack_snapshot(base,opt,scaler,world)
        ranks=[r['rng'] for r in packed['rank_states']]
        rank_scalers=[r['scaler'] for r in packed['rank_states']]
        def commit():
            payload=dict(schema=P.SCHEMA,campaign_sha256=spec['content_hash'],
            runtime=api.expected_runtime(spec),model=packed['shared']['model'],optimizer=packed['shared']['optimizer'],
            scaler=rank_scalers[0],state=copy.deepcopy(state),rank_states=ranks,rank_scalers=rank_scalers)
            if not R.finite_state((payload['model'],payload['optimizer'],payload['scaler'])):
                raise FloatingPointError('Nonfinite checkpoint not committed')
            atomic_torch_save(payload,path)
        R.root_call(commit,rank,world)


    def restore(path,base,opt,scaler,spec,arm,rank,world):
        row=trusted_load(path);state=row['state'];steps=recipe()['steps_per_epoch']
        if (row.get('schema')!=P.SCHEMA or row.get('campaign_sha256')!=spec['content_hash']
                or row['runtime']!=api.expected_runtime(spec) or state['task']!=P.task(arm)
                or len(row['rank_states'])!=world or not 0<=state['step']<=recipe()['total_steps']
                or len(row.get('rank_scalers',[]))!=world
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
        validate_rank_state=ctx.restart.validate_rank_state
        for rank_state in row['rank_states']:
            validate_rank_state(base,rank_state,
                cuda_state_bytes=spec['runtime'].get('gpu',{}).get('cuda_rng_state_bytes'),cuda_devices=world)
        base.load_state_dict(row['model'],strict=True);opt.load_state_dict(row['optimizer'])
        if not ctx.model.healthy(base):raise ValueError('Degenerate restored prototype bank')
        if any(s!=row['scaler'] for s in row['rank_scalers']):raise ValueError('Rank scaler records differ')
        scaler.load_state_dict(row['rank_scalers'][rank])
        if opt.step_counter!=state['successful_updates']%6 or not math.isfinite(scaler.get_scale()) or scaler.get_scale()<=0:
            raise ValueError('Optimizer/scaler progress differs from committed successful updates')
        compare=ctx.restart.compare
        compare(base.state_dict(),row['model'],exact=True)
        compare(opt.state_dict(),row['optimizer'],exact=True)
        compare(scaler.state_dict(),row['scaler'],exact=True)
        return copy.deepcopy(state),row['rank_states'][rank]


    def validate(base,iterator,device,rank,world,events,*,audit=False):
        if events<=0 or events%512: raise ValueError('Complete validation batches required')
        base.eval();scores=[];truths=[];precision=None;start=time.monotonic();mode_rows=[]
        for offset in range(0,events//512,100):
            if R.stopping(device,world): return None
            def chunk():
                nonlocal precision
                with torch.no_grad(),model_precision(base,device,training=False):
                    for i in range(offset,min(offset+100,events//512)):
                        values,y=R.tensors(next(iterator),device)
                        diagnostic=(ctx.observations.collect(i<POLICY['mode_diagnostic_batches'],labels=y)
                            if ctx.config.method=='modes' else nullcontext({}))
                        with diagnostic as mode_row, (
                                audit_precision(base,expected_dtype=torch.float32) if audit and i==0 else ExitStack()) as observed:
                            pred=base(*values).float()
                        if mode_row:mode_rows.append(mode_row['true_class_statistics'])
                        if len(y)!=512 or not torch.isfinite(pred).all(): raise ValueError('Invalid FP32 validation')
                        if audit and i==0: precision=observed
                        scores.append(pred.cpu().numpy());truths.append(y.cpu().numpy())
            R.root_call(chunk,rank,world)
        def finish():
            start_metrics=time.monotonic();logits,y=np.concatenate(scores),np.concatenate(truths)
            result=classification_metrics(logits,y)
            result.update(seconds=time.monotonic()-start,metric_seconds=time.monotonic()-start_metrics)
            if mode_rows:
                counts=np.sum([r['counts'] for r in mode_rows],axis=0)
                sums=np.sum([r['responsibility_sum'] for r in mode_rows],axis=0)
                mean=sums/np.maximum(counts[:,None],1)
                h=-(mean*np.log(np.maximum(mean,np.finfo(np.float64).tiny))).sum(-1)
                conditional=np.sum([r['entropy_sum'] for r in mode_rows],axis=0)/np.maximum(counts,1)
                result['mode_diagnostics']=dict(events=int(counts.sum()),true_class_counts=counts.tolist(),
                    mean_responsibility=mean.tolist(),entropy_mean=h.tolist(),mean_entropy=conditional.tolist(),
                    specialization=(h-conditional).tolist(),sample='first_at_most_16_validation_batches_not_full_population')
            if audit: result['precision']=precision
            return result
        return R.root_call(finish,rank,world)


    def audit_training(output,spec,arm):
        if P.checked(Path(output)/'production/campaign.json')!=spec:raise ValueError('Production campaign copy differs')
        from part_ev_state_fullscale.reporting import validate_training
        from part_ev_message_study.controls import runtime_identity
        result=validate_training(Path(output)/'production',spec,P.task(arm),runtime_identity(api.expected_runtime(spec)))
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
        deployment=ctx.model.deployment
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
        deployment=ctx.model.deployment
        if (saved['validation']!=best or saved['runtime']!=api.expected_runtime(spec)
                or saved['task']!=P.task(arm) or saved.get('deployment')!=deployment(arm)
                or saved.get('source_sha256')!=spec['source_sha256'] or not R.finite_state(saved['model'])):
            raise ValueError('Selected model/validation/deployment provenance changed')


    def train(output,spec,arm,device,rank,world):
        if arm!='candidate':raise ValueError('Only the candidate is authorized for production')
        run=P.run_directory(output,arm)
        with ExitStack() as guard:
            R.root_call(lambda:guard.enter_context(P.file_lock(run/'.training.lock',blocking=False)) and None,rank,world)
            if R.root_call(lambda:(run/'training_complete.json').exists(),rank,world):
                R.root_call(lambda:api.audit_training(output,spec,arm),rank,world);return
            base,model,opt,scaler=R.fresh(arm,device,world)
            def metadata():
                row=optimizer_metadata(base,opt);path=run/'optimizer.json'
                if path.exists() and P.read(path)!=row: raise ValueError('Optimizer contract changed')
                if not path.exists(): P.write(path,row)
            R.root_call(metadata,rank,world)
            state,rng=api.initial_state(arm),None;last=run/'last.pt'
            if R.root_call(last.exists,rank,world):
                state,rng=R.all_call(lambda:api.restore(last,base,opt,scaler,spec,arm,rank,world),world)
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
                        api.save(last,base,opt,scaler,state,spec,rank,world);raise SystemExit(75)
                    if state['validated_checks']<state['step']//recipe()['steps_per_epoch']:
                        api.save(last,base,opt,scaler,state,spec,rank,world)
                        metric=api.validate(base,val_iterator,device,rank,world,recipe()['validation_events_per_epoch'])
                        if metric is None: raise SystemExit(75)
                        state['validated_checks']+=1;state['validation_seconds']+=metric['seconds']
                        metric.update(check=state['validated_checks'],step=state['step'],task=P.task(arm),
                                      campaign_sha256=spec['content_hash'])
                        if metric['accuracy']>state['best_accuracy']:
                            state.update(best_accuracy=metric['accuracy'],best_check=metric['check'],
                                         best_file=f"selected/check_{metric['check']:02d}.pt")
                            def write_selected():
                                deployment=ctx.model.deployment
                                path=run/state['best_file']
                                atomic_torch_save(dict(model=base.state_dict(),task=P.task(arm),
                                    deployment=deployment(arm),source_sha256=spec['source_sha256'],
                                    runtime=api.expected_runtime(spec),campaign_sha256=spec['content_hash'],
                                    validation=metric),path)
                                return P.sha(path)
                            state['best_checkpoint_sha256']=R.root_call(write_selected,rank,world)
                        R.root_call(lambda:P.write(run/'validation'/f"check_{metric['check']:02d}.json",metric),rank,world)
                        api.save(last,base,opt,scaler,state,spec,rank,world)
                        if rank==0: R.log('validation',**metric)
                    if state['step']==recipe()['total_steps']:
                        def finish():
                            api.verify_completion(run,state,spec,arm)
                            if P.sha(run/state['best_file'])!=state['best_checkpoint_sha256']:
                                raise ValueError('Selected candidate changed before completion')
                            selected=trusted_load(run/state['best_file'])
                            atomic_torch_save(selected,run/'best_model_val.pt')
                            P.write(run/'training_complete.json',dict(state,campaign_sha256=spec['content_hash'],
                                runtime=api.expected_runtime(spec),best_checkpoint_sha256=P.sha(run/'best_model_val.pt')))
                            api.audit_training(output,spec,arm)
                        R.root_call(finish,rank,world);return
                    start=time.monotonic()
                    batch=R.all_call(lambda:next(iterator),world);values,truth=R.tensors(batch,device)
                    if not R.agree(len(truth)==spec['resources']['local_batch'],device,world):
                        raise ValueError('Incomplete training batch on at least one rank')
                    result=R.step(base,model,opt,scaler,values,truth,state['step'],world)
                    state['step']+=1;state['amp_skipped_steps']+=result['skipped']
                    state['train_seconds']+=time.monotonic()-start
                    if rank==0 and state['step']%100==0:
                        R.log('training',task=P.task(arm),step=state['step'],loss=result['loss'],
                            global_jets_per_second=state['step']*512/state['train_seconds'],
                            amp_skipped_steps=state['amp_skipped_steps'])
                    if state['step']%1000==0:
                        if state['amp_skipped_steps']>=.05*state['step']: raise ValueError('Excessive AMP skips')
                        api.save(last,base,opt,scaler,state,spec,rank,world)
                        if result['mechanism']:R.log('mechanism',task=P.task(arm),step=state['step'],**result['mechanism'])
            finally:
                if train_loader is not None: shutdown_loader(train_loader)
                if val_loader is not None: shutdown_loader(val_loader)


    def evaluate(output,spec,arm,device):
        if arm!='candidate':raise ValueError('Only the candidate is authorized for production')
        run=P.run_directory(output,arm);trained=api.audit_training(output,spec,arm)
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
            if not ctx.model.healthy(base):raise ValueError('Degenerate selected prototype bank')
            head_diagnostics=ctx.diagnostics.sample(base,device)
            for module in base.modules():
                if hasattr(module,'_counter'): module._counter=5
            predictions=[];labels=[];records=[]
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
                    scores=[];truths=[]
                    with torch.no_grad(),model_precision(base,device,training=False):
                        for batch in finite_validation_loader(spec['inventory'],record):
                            if R.stopped(): raise SystemExit(75)
                            values,y=R.tensors(batch,device)
                            pred=base(*values).float().cpu().numpy()
                            if not np.isfinite(pred).all(): raise ValueError('Nonfinite FP32 predictions')
                            scores.append(pred);truths.append(y.cpu().numpy())
                    logits,y=np.concatenate(scores),np.concatenate(truths)
                    if len(y)!=record['num_entries']: raise ValueError('Incomplete evaluation file')
                    atomic_npz(path,logits=logits,labels=y)
                    P.write(sidecar,dict(contract=contract,sha256=P.sha(path)))
                with np.load(path,allow_pickle=False) as saved:
                    logits,y=saved['logits'],saved['labels']
                    if (logits.shape!=(record['num_entries'],10) or y.shape!=(record['num_entries'],)
                            or not np.issubdtype(y.dtype,np.integer) or not np.isfinite(logits).all()
                            or np.any(y<0) or np.any(y>=10)): raise ValueError('Invalid cached predictions')
                    predictions.append(logits);labels.append(y)
                records.append(P.read(sidecar));R.log('full_validation_file',arm=arm,completed=i+1,total=50)
            logits,y=np.concatenate(predictions),np.concatenate(labels)
            if len(y)!=5_000_000 or not np.array_equal(np.bincount(y,minlength=10),np.full(10,500000)):
                raise ValueError('Expected full balanced 5M validation')
            metrics=classification_metrics(logits,y,rejection=True)
            P.write(directory/'metrics.json',dict(task=P.task(arm),campaign_sha256=spec['content_hash'],
                checkpoint_sha256=checksum,identity_manifest=records,metrics=metrics,
                head_diagnostics=head_diagnostics))


    def report(output,spec):
        from part_ev_message_study.controls import validate_evaluation
        arm='candidate';trained=api.audit_training(output,spec,arm)
        result,labels=validate_evaluation(Path(output)/'production',spec,P.task(arm),trained,recompute=classification_metrics)
        if ctx.config.method=='modes':result['head_diagnostics']=P.read(P.run_directory(output,arm)/'full_validation/metrics.json')['head_diagnostics']
        row=P.hashed(dict(complete=True,method=ctx.config.method,launch_sha256=spec['launch_sha256'],
            campaign_sha256=spec['content_hash'],model=result,platform='tigris',
            resources=spec['resources'],benchmark_sha256=spec['benchmark_sha256'],
            production_arms=['candidate'],new_control_trained=False,independent_test=False,
            scheduler_allocations=ctx.status.allocated_cost(output),
            note='Single-seed full validation overlaps selection. No new control was trained. Tigris one-GH200/native-BatchNorm results are platform-labelled, not a matched SPORC comparison.'))
        directory=Path(output)/'production/reports';P.write(directory/'report.json',row)
        m=result['metrics']
        lines=['# '+ctx.config.title+' — Tigris','',row['note'],'',
            f"Accuracy: {100*m['accuracy']:.4f}%; macro OVO AUC: {m['macro_auc_ovo']:.6f}; accuracy-selected check: {result['best_check']}.",'',
            '| Check | Updates | Validation accuracy (%) |','|---:|---:|---:|']
        for check in result['validation_checks']:
            lines.append(f"| {check['check']} | {check['step']:,} | {100*check['accuracy']:.4f} |")
        lines+=['','## QCD rejection','',
            '| Signal | Efficiency | Rejection |','|---|---:|---:|']
        for signal,targets in m['qcd_rejection'].items():
            for target,entry in targets.items():
                value='ZB' if entry['rejection'] is None else f"{entry['rejection']:.2f}"
                lines.append(f'| {signal} | {100*float(target):g}% | {value} |')
        directory.mkdir(parents=True,exist_ok=True)
        if ctx.config.method=='modes':lines+=['','Mode diagnostics are descriptive; no balancing, reset, reseeding or head changes were applied.']
        (directory/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        return row

    exported=locals()
    api.__dict__.update(**{n:exported[n] for n in ["expected_runtime","verify_runtime","initial_state","save","restore","validate","audit_training","verify_completion","train","evaluate","report"]})
    return api
