"""Original scientific gates plus separate actual two-rank execution proofs."""
from copy import deepcopy
from pathlib import Path
import time
from types import SimpleNamespace
import torch
import torch.distributed as dist
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load,capture_rank_state
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_screen.data import batch_fingerprint
from part_ev_screen.precision import model_precision
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from .retention import CheckpointStore
from part_ev_frontier_sporc.memory_lifecycle import Phase
from part_ev_frontier_sporc.memory_policy import POLICY as MEMORY_POLICY


def create(ctx):
    R=ctx.runtime;S=ctx.restart;cfg=ctx.config;P=ctx.protocol
    def close(a,b,*,gradient=False,amp=False):
        stem='amp_' if amp else '';kind='gradient' if gradient else 'forward'
        rtol=cfg.PARITY[stem+kind+'_rtol'];atol=cfg.PARITY[stem+kind+'_atol']
        torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
        return float(((a.detach().double()-b.detach().double()).abs()/(atol+rtol*b.detach().double().abs())).max()) if a.numel() else 0.

    def identity(device,rank,world,*,amp=False):
        control,_,_,_=R.fresh('control',device,world,trim=False)
        candidate,_,_,_=R.fresh('candidate',device,world,trim=False)
        layout=state_inventory(control);keys=set(control.state_dict())
        common=lambda m:{k:v for k,v in m.state_dict().items() if k in keys}
        exact_state(common(candidate),common(control),layout)
        with torch.no_grad():
            from part_ev_state_compare.model import state_branches
            R.seed_everything(190)
            for branch in state_branches(control):branch.output.normal_(std=.02)
        copied=candidate.state_dict();copied.update(control.state_dict());candidate.load_state_dict(copied)
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device);starts={};records={}
        try:
            for label,base in [('control',control),('candidate',candidate)]:
                base.train();R.seed_everything(601+rank)
                starts[label]=dict(weights=S.cpu_copy(base.state_dict()),rng=capture_rank_state(base))
            for label,base in [('control',control),('candidate',candidate)]:
                def trial():
                    base.load_state_dict(starts[label]['weights']);base.zero_grad(set_to_none=True)
                    from part_ev_fullscale.checkpoint import restore_rank_state
                    restore_rank_state(base,starts[label]['rng'])
                    exact_state(S.cpu_copy(base.state_dict()),starts[label]['weights'],state_inventory(base))
                    with model_precision(base,device,training=amp):pred=base(*values);loss=torch.nn.functional.cross_entropy(pred.float(),y)
                    loss.backward()
                    if not bool(loss.isfinite()):raise ValueError('Nonfinite DDP identity')
                    native_dtype=torch.float16 if amp and device.type=='cuda' else torch.float32
                    expected=torch.float32 if label=='candidate' and cfg.method in ('origin','radiation','covariance') else native_dtype
                    if pred.dtype!=expected:raise ValueError('Declared native/candidate output precision changed')
                    grads={n:p.grad.detach().clone() for n,p in base.named_parameters() if n in keys and p.grad is not None}
                    if set(grads)!={n for n,_ in control.named_parameters()}:raise ValueError('Missing native gradient inventory')
                    return dict(output=pred.detach().float(),dtype=str(pred.dtype),grads=grads,state=S.cpu_copy(common(base)),rng=capture_rank_state(base))
                # Fixed disposable warmup and exact restoration, not production warmup.
                trial();records[label]=[trial(),trial()]
            ratios=[];post_states=[]
            for a,b in ((records['control'][0],records['control'][1]),(records['candidate'][0],records['candidate'][1]),
                        (records['control'][0],records['candidate'][0]),(records['control'][1],records['candidate'][1])):
                ratios.append(close(a['output'],b['output'],amp=amp))
                ratios.extend(close(a['grads'][n],b['grads'][n],gradient=True,amp=amp) for n in a['grads'])
                S.compare(a['rng'],b['rng'],exact=True)
                post_states.append(post_forward_state(b['state'],a['state'],layout,cfg.source.IDENTITY_POLICY))
            return dict(passed=True,rank=rank,amp=amp,world_size=world,normalization='SyncBatchNorm' if world==2 else 'local_BatchNorm_diagnostic',
                fixed_restored_trials=True,retries=0,optimizer_steps=0,maximum_ratio=max(ratios),
                shared_gradients=len(records['control'][0]['grads']),control_dtype=records['control'][0]['dtype'],
                candidate_dtype=records['candidate'][0]['dtype'],native_rng_exact=True,post_forward_states=post_states)
        finally:ctx.model.close(control);ctx.model.close(candidate)

    def distributed(device,rank,world):
        if world!=2:raise ValueError('Two-rank distributed execution required')
        base,model,opt,scaler=R.fresh('candidate',device,world,trim=False)
        reference=None
        try:
            ctx.source('verification').activate(base)
            reference=torch.nn.SyncBatchNorm.convert_sync_batchnorm(ctx.model.build_model('candidate',trim=False)).to(device)
            reference.load_state_dict(base.state_dict())
            for owner in (base,reference):
                owner.train()
                for module in owner.modules():
                    if isinstance(module,torch.nn.Dropout):module.p=0.
                    if isinstance(getattr(module,'dropout',None),float):module.dropout=0.
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,13),rank,world),device)
            outputs=[];gradients=[]
            for owner in (reference,model):
                raw=reference if owner is reference else base;raw.zero_grad(set_to_none=True)
                with model_precision(raw,device,training=False):pred=owner(*xs);torch.nn.functional.cross_entropy(pred.float(),y).backward()
                outputs.append(pred.detach())
                if owner is reference:
                    for p in reference.parameters():
                        if p.grad is None:p.grad=torch.zeros_like(p)
                        dist.all_reduce(p.grad);p.grad.div_(world)
                gradients.append({n:p.grad for n,p in raw.named_parameters()})
            ratio=close(outputs[1],outputs[0]);active=[]
            for name,actual in gradients[1].items():
                if actual is None or not bool(actual.isfinite().all()):raise ValueError('Disconnected distributed parameter: '+name)
                ratio=max(ratio,close(actual,gradients[0][name],gradient=True))
                if ctx.model.head_key(name) and bool(actual.abs().max()>0):active.append(name)
            expected={n for n,_ in base.named_parameters() if ctx.model.head_key(n)}
            if set(active)!=expected:raise ValueError('Distributed active-head gradient coverage incomplete')
            cases=[]
            for n in (1,1 if rank==0 else 9,17):
                xs,y=R.tensors(R.split_batch(R.fixed_batch(8,n),rank,world),device)
                R.step(base,model,opt,scaler,xs,y,0,world,amp=False)
                if any(p.grad is None or not bool(p.grad.isfinite().all()) for p in base.parameters()):raise ValueError('Degenerate rank graph disconnected')
                cases.append(n)
            return dict(passed=True,rank=rank,world_size=2,normalization='SyncBatchNorm',manual_gradient_average=True,
                maximum_ratio=ratio,active_parameters=active,rank_multiplicities=cases,find_unused_parameters=False)
        finally:
            ctx.model.close(base)
            if reference is not None:ctx.model.close(reference)

    def failure_coordination(device,rank,world):
        base,model,opt,scaler=R.fresh('candidate',device,world,trim=False)
        try:
            for kind in ('empty','nonfinite'):
                xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
                if rank==0:
                    if kind=='empty':xs[3][0]=False
                    else:xs[1][0,0,0]=float('nan')
                caught=False
                try:R.step(base,model,opt,scaler,xs,y,0,world)
                except (ValueError,FloatingPointError,RuntimeError):caught=True
                if not R.agree(caught,device,world) or opt.step_counter!=0:raise ValueError('Rank invalid-input coordination failed')
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
            for i in range(64):
                row=R.step(base,model,opt,scaler,xs,y,i,world)
                if not row['skipped']:break
            else:raise ValueError('AMP never settled')
            before=S.cpu_copy(opt.state_dict());weights=S.cpu_copy(dict(base.named_parameters()))
            opt.zero_grad(set_to_none=True)
            with model_precision(base,device,training=True):loss=torch.nn.functional.cross_entropy(model(*xs).float(),y)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            if rank==0:next(p for p in base.parameters() if p.grad is not None).grad.view(-1)[0]=float('inf')
            if R.optimizer_step(opt,scaler,list(base.parameters()),device,world)!=1:raise ValueError('Overflow was not a joint skip')
            S.compare(S.cpu_copy(opt.state_dict()),before,exact=True)
            S.compare(S.cpu_copy(dict(base.named_parameters())),weights,exact=True)
            if R.step(base,model,opt,scaler,xs,y,4,world)['skipped']:raise ValueError('Finite update after controlled overflow failed')
            caught=False
            try:R.all_call(lambda:(_ for _ in ()).throw(OSError('rank-local probe')) if rank==0 else None,world)
            except RuntimeError:caught=True
            if not R.agree(caught,device,world):raise ValueError('Rank-local I/O did not propagate')
            head=getattr(base.mod,{'origin':'origin_tracking','radiation':'radiation','covariance':'covariance'}[cfg.method])
            cell=head.forward.__closure__[head.forward.__code__.co_freevars.index('native_forward')]
            original=cell.cell_contents
            def failing(*args,**kwargs):
                if rank==0:raise FloatingPointError('Injected rank-local head fit/matrix failure')
                return original(*args,**kwargs)
            before=S.cpu_copy(opt.state_dict());weights=S.cpu_copy(dict(base.named_parameters()))
            cell.cell_contents=failing;caught=False
            try:
                try:R.step(base,model,opt,scaler,xs,y,5,world)
                except RuntimeError:caught=True
            finally:cell.cell_contents=original
            if not R.agree(caught,device,world):raise ValueError('Head failure did not reach both ranks before later SyncBN')
            S.compare(S.cpu_copy(opt.state_dict()),before,exact=True)
            S.compare(S.cpu_copy(dict(base.named_parameters())),weights,exact=True)
            previous=R.STOP
            try:
                R.STOP=rank==0
                if not R.stopping(device,world):raise ValueError('Rank-local planned stop did not propagate')
            finally:R.STOP=previous
            return dict(passed=True,rank=rank,world_size=2,invalid_inputs=True,rank_local_io=True,rank_local_head=True,
                coordinated_overflow=True,parameters_and_optimizer_unchanged_on_skip=True,success_after=True,coordinated_stop=True)
        finally:ctx.model.close(base)

    def learning(device,rank,world):
        base,model,opt,scaler=R.fresh('candidate',device,world,trim=False)
        before=S.cpu_copy({n:p for n,p in base.named_parameters() if ctx.model.head_key(n)});maxima={n:0. for n in before}
        history=[];success=0
        for i in range(64):
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7+i%3),rank,world),device)
            row=R.step(base,model,opt,scaler,xs,(y+i)%10,i,world)
            history.append({k:v for k,v in row.items() if k not in ('precision','diagnostics')});success+=1-row['skipped']
            for n,p in base.named_parameters():
                if n in maxima and p.grad is not None and bool(p.grad.isfinite().all()):maxima[n]=max(maxima[n],float(p.grad.abs().max()))
            if success==16:break
        if success!=16:raise ValueError('Distributed Ranger did not settle')
        records=[]
        for n,p in base.named_parameters():
            if n in maxima:
                update=float((p.detach().cpu()-before[n]).abs().max())
                if (not n.endswith('.bias') and maxima[n]<=0) or not math_finite(update):raise ValueError('Distributed component failed to learn')
                records.append(dict(name=n,gradient_max=maxima[n],maximum_update=update))
        return base,model,opt,scaler,dict(passed=True,rank=rank,world_size=world,attempts=len(history),successful_updates=16,history=history,parameters=records)

    def continuation(base,model,opt,scaler,device,rank,world,output,learning_proof):
        directory=Path(output);initial_state=ctx.engine.initial_state()
        base.mod.trimmer.enabled=True;base.mod.trimmer._counter=5
        successful=max((m['step'] for m in opt.inner.state.values()),default=0);origin=learning_proof['attempts']
        counts=empty_population()
        for update in learning_proof['history']:counts=add_population(counts,update['physical_counts'])
        initial_state.update(step=origin,successful_updates=successful,amp_skipped_steps=origin-successful,
            train_batches_consumed=origin,physical_train=counts)
        auth=dict(probe='frontier_seven_update_v1',origin=origin,diagnostic_validation_interval=4,diagnostic_validation_batches=1)
        generator=torch.Generator().manual_seed(101);generators={k:generator.get_state() for k in ('train','val')}
        initial=S.snapshot(base,opt,scaler,initial_state,auth,loader_generators=generators,world=world)
        path=directory/'initial.pt';R.root_call(lambda:atomic_torch_save(initial,path),rank,world)
        refs=[];trials=[]
        for trial in ('uninterrupted','repeat','disk','resumed'):
            store=CheckpointStore(directory/trial,'isolated_ddp_transaction')
            saved=R.all_call(lambda:trusted_load(path),world) if trial in ('disk','resumed') else initial
            state=S.restore(saved,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
            S.exact_loaded(saved,base,opt,scaler,state,auth,generators,world)
            rows=[];errors={}
            for i in range(7):
                if trial=='resumed' and i==3:
                    middle=S.snapshot(base,opt,scaler,state,auth,loader_generators=generators,world=world)
                    mid=directory/'middle.pt';R.root_call(lambda:atomic_torch_save(middle,mid),rank,world)
                    middle=R.all_call(lambda:trusted_load(mid),world)
                    state=S.restore(middle,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
                    S.exact_loaded(middle,base,opt,scaler,state,auth,generators,world)
                raw=R.split_batch(R.fixed_batch(8,7+i%3),rank,world);xs,y=R.tensors(raw,device)
                row=R.step(base,model,opt,scaler,xs,y,state['step'],world)
                if row['skipped']:raise ValueError('Settled distributed continuation skipped')
                state['step']+=1;state['successful_updates']+=1;state['train_batches_consumed']+=1
                state['physical_train']=add_population(state['physical_train'],row['physical_counts'])
                if i==3:
                    state['phase']='validation_pending'
                    pending=S.snapshot(base,opt,scaler,state,auth,loader_generators=generators,world=world)
                    R.root_call(lambda:store.publish(pending),rank,world)
                    base.eval()
                    def validate_root():
                        with torch.no_grad(),model_precision(base,device,training=False):
                            logits=base(*xs)
                            if not bool(logits.isfinite().all()):raise ValueError('Invalid probe validation')
                            accuracy=float(logits.argmax(1).eq(y).float().mean())
                        selected=store.root/'selected/check_01.pt';atomic_torch_save(dict(model=S.cpu_copy(base.state_dict())),selected)
                        check=store.root/'validation/check_01.json';P.write(check,P.hashed(dict(check=1,accuracy=accuracy,fixture='isolated_ddp')))
                        return dict(file='selected/check_01.pt',sha256=P.sha(selected),check_sha256=P.sha(check),accuracy=accuracy)
                    with Phase('validation_probe',base,device,coordinate=lambda action:R.all_call(action,world)):
                        selected=R.root_call(validate_root,rank,world)
                    state.update(validated_checks=1,validation_batches_consumed=1,phase='train',best_check=1,best_accuracy=selected['accuracy'],
                        best_file=selected['file'],best_checkpoint_sha256=selected['sha256'],
                        physical_validation=dict(empty_population(),jets=8//world),checks=[dict(file='validation/check_01.json',sha256=selected['check_sha256'])])
                    commit=S.snapshot(base,opt,scaler,state,auth,loader_generators=generators,world=world)
                    R.root_call(lambda:store.publish(commit),rank,world)
                    commit=R.all_call(store.load,world);state=S.restore(commit,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
                current=S.snapshot(base,opt,scaler,state,auth,loader_generators=generators,world=world)
                if trial=='uninterrupted':refs.append((row['loss'],current))
                else:
                    loss,expected=refs[i]
                    if abs(row['loss']-loss)>min(cfg.PARITY['loss_absolute'],cfg.PARITY['loss_atol']+cfg.PARITY['loss_rtol']*abs(loss)):
                        raise ValueError('Distributed continuation loss bound')
                    for key in ('model','optimizer'):S.compare(current['shared'][key],expected['shared'][key],errors=errors)
                    S.compare(current['rank_states'],expected['rank_states'],exact=True)
                rows.append(dict(attempt=i+1,loss=row['loss'],skipped=0,lookahead=row['lookahead'],scale=row['scale'],
                    input_sha256=batch_fingerprint(raw),validated_checks=state['validated_checks']))
            trials.append(dict(trial=trial,exact_restore=True,validation_transaction=True,updates=rows,**errors))
        return dict(passed=True,rank=rank,world_size=world,updates=7,full_state=True,validation_transaction=True,
            diagnostic_validation_interval=4,production_interval_unchanged=20000,trials=trials,memory_lifecycle=MEMORY_POLICY)

    def native_proofs(spec,output,device,rank,world,raw_replay,real_continuation,metrics):
        V=ctx.source('verification');B=ctx.source('benchmark');local_s=ctx.source('restart');checks={}
        start=time.monotonic();root=Path(output)/'probes/native'/f'rank_{rank}'
        def gate(name,action):
            if R.stopping(device,world):raise TimeoutError('Native verification incomplete at safe deadline')
            checks[name]=R.all_call(action,world)
            if R.stopping(device,world):raise TimeoutError('Native verification incomplete at safe deadline')
            if rank==0:R.log('native_gate',method=cfg.method,gate=name,passed=checks[name].get('passed'))
        gate('math',lambda:V.math_checks(device))
        if cfg.method=='grammar':gate('geometry',V.geometry_checks);gate('overlap',lambda:V.overlap(device))
        for suffix,amp in (('fp32',False),('amp',True)):
            gate('identity_'+suffix,lambda:V.identity(device,amp=amp))
            gate('active_'+suffix,lambda:V.active_parity(device,amp=amp))
            gate('boundaries_'+suffix,lambda:V.boundaries(device,amp=amp))
            if cfg.method=='manybody':gate('tiles_'+suffix,lambda:V.tile_equivalence(device,amp=amp))
            if cfg.method=='frames':
                gate('chunks_'+suffix,lambda:V.chunk_equivalence(device,amp=amp))
                gate('attention_'+suffix,lambda:V.attention_semantics(device,amp=amp))
        gate('failure_detection',lambda:V.failures(device))
        model,opt,scaler,proof=R.all_call(lambda:V.learning(device),world);checks['learning']=proof
        try:
            if cfg.method in ('radiation','covariance'):gate('adversarial_stress',lambda:V.adversarial_stress(device,events=256,particles=128))
            gate('restart',lambda:local_s.probe(model,opt,scaler,device,root/'probes/restart'))
        finally:ctx.model.close(model)
        checks['stream_replay']=deepcopy(raw_replay)
        checks['stream_replay']['model_continuation']=real_continuation
        gate('retention',lambda:B.transaction_probe(root))
        gate('profile',lambda:ctx.source('diagnostics').profile(device))
        checks['metrics']=metrics
        ctx.native_evidence.validate_checks(checks,spec['native_proof_spec'])
        return dict(rank=rank,device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
            normalization='local_native_BatchNorm',seconds=time.monotonic()-start,checks=checks)

    return SimpleNamespace(close=close,identity=identity,distributed=distributed,failure_coordination=failure_coordination,
        learning=learning,continuation=continuation,native_proofs=native_proofs)


def empty_population():
    from .population import empty_counts
    return empty_counts()

def add_population(a,b):
    from .population import add_counts
    return add_counts(a,b)

def math_finite(value):
    import math
    return math.isfinite(value)
