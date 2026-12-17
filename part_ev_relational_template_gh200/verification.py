"""Independent model proofs plus actual distributed gradients/learning/restart."""
from copy import deepcopy
from pathlib import Path
import torch
from part_ev_relational_template import verification as V,fixtures
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load,capture_rank_state,restore_rank_state
from part_ev_screen.data import batch_fingerprint
from part_ev_screen.precision import model_precision
from part_ev_relational_template.health import compare_observations
from part_ev_relational_template.observations import raw_capture
from .restart import health_raw

def activate(base):V.activate(base)


def compiler_checks(ctx,spec,device,rank,world,session,*,distributed=True):
    """Repeat independent compiled/eager proofs; disposable state never enters training."""
    import time
    from scripts import diagnose_part_ev_relational_solver_efficiency as E
    from scripts import diagnose_part_ev_relational_compiled_scaling as G
    start=time.monotonic();session.phase='qualification'
    sweeps=[];models=[];derivatives=[]
    stage='sweeps'
    try:
        with session.eager_reference():
            E.sweep_qualification(session.execution,device,sweeps)
            stage='full_model'
            E.full_model_qualification(spec,device,session.execution,models)
            stage='distributed_gradients'
            gradients=G.gradient_probe(spec,device,rank,world if distributed else 1,session.execution,derivatives)
    except Exception as error:
        import os
        job=os.environ.get('SLURM_JOB_ID','local')
        if job!='local' and not job.isdigit():raise ValueError('Invalid compiler failure job identity') from error
        path=session.output/'probes'/f'compiler_qualification_failure_{job}_rank_{rank}.json'
        if path.exists():raise FileExistsError('Compiler failure evidence already exists; preserve it') from error
        ctx.protocol.write(path,ctx.protocol.hashed(dict(passed=False,phase=stage,rank=rank,world_size=world,
            seconds=time.monotonic()-start,sweep_qualification=sweeps,full_model_qualification=models,
            gradient_cases=derivatives,error=type(error).__name__+': '+str(error)[:8192],authorizes_training=False)))
        raise
    return dict(passed=True,rank=rank,world_size=world,policy=__import__(__package__+'.execution',fromlist=['POLICY']).POLICY,
        sweep_qualification=sweeps,full_model_qualification=models,gradients=gradients,
        seconds=time.monotonic()-start,optimizer_updates=0,execution=session.evidence())

def independent(device,rank,world,R,*,output,spec,gpu,job_id):
    result={}
    for key,fn in [('math',lambda:V.math_checks(device)),
                   ('identity_fp32',lambda:V.identity(device)),('identity_amp',lambda:V.identity(device,amp=True)),
                   ('active_fp32',lambda:V.active(device)),('active_amp',lambda:V.active(device,amp=True)),
                   ('execution',lambda:V.execution(device)),('failures',lambda:V.failures(device))]:
        row=R.all_call(fn,world)
        if row.get('execution')=='gh200':row['execution']='actual_GH200_local'
        result[key]=row
    return dict(rank=rank,device=torch.cuda.get_device_name(device),checks=result)

def normalization(ctx,device,rank,world):
    """Actual NCCL SyncBN population arithmetic and zero-head native identity."""
    from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
    from .config import IDENTITY_POLICY
    from part_ev_relational_template.restart import compare
    if world!=2 or device.type!='cuda':raise ValueError('SyncBN admission requires two actual CUDA ranks')
    R=ctx.runtime;identities={}
    for suffix,amp in (('fp32',False),('amp',True)):
        outputs=[];states=[];rngs=[];grads=[];sync_modules=None
        for arm in ('control','candidate'):
            base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
            common=lambda:{n:v for n,v in base.state_dict().items() if not ctx.model.head_key(n)}
            if arm=='control':layout=state_inventory(base);initial=deepcopy(common())
            else:exact_state(common(),initial,layout)
            names=[n for n,m in base.named_modules() if isinstance(m,torch.nn.SyncBatchNorm)]
            if not names or any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and not isinstance(m,torch.nn.SyncBatchNorm) for m in base.modules()):
                raise ValueError('All retained native BatchNorm modules must synchronize')
            if sync_modules is not None and names!=sync_modules:raise ValueError('Normalization inventory differs by arm')
            sync_modules=names;R.seed_everything(991+rank)
            xs,y=R.tensors(R.split_batch(R.fixed_batch(20,7),rank,world),device)
            base.train()
            with model_precision(base,device,training=amp):
                pred=model(*xs);loss=torch.nn.functional.cross_entropy(pred.float(),y)
            loss.backward()
            outputs.append(pred.detach().clone());states.append(deepcopy(common()));rngs.append(capture_rank_state(base))
            grads.append({n:p.grad.detach().clone() for n,p in base.named_parameters() if not ctx.model.head_key(n)})
            ctx.model.assert_clear(base);del base,model,opt,scaler
        compare(rngs[1],rngs[0],exact=True)
        state=post_forward_state(states[1],states[0],layout,IDENTITY_POLICY)
        identities[suffix]=dict(passed=True,native_rng_exact=True,amp=amp,sync_modules=sync_modules,
            post_forward_state=state,value=V.comparison(outputs[1],outputs[0],1e-5,1e-6),
            native_gradients={n:V.comparison(grads[1][n],grads[0][n],1e-4,1e-5) for n in grads[0]})
    # Standalone module isolates the global-population normalization mechanism,
    # including unequal rank counts, from dropout/trimming in the full backbone.
    g=torch.Generator().manual_seed(334)
    all_x=torch.randn(8,4,7,generator=g).to(device).requires_grad_()
    weights=torch.randn(8,4,7,generator=g).to(device)
    native=torch.nn.BatchNorm1d(4).to(device)
    sync=torch.nn.SyncBatchNorm(4).to(device);sync.load_state_dict(native.state_dict())
    expected=native(all_x);(expected*weights).sum().backward()
    start,stop=((0,3) if rank==0 else (3,8))
    local=all_x.detach()[start:stop].clone().requires_grad_();observed=sync(local)
    (observed*weights[start:stop]).sum().backward()
    for parameter in sync.parameters():torch.distributed.all_reduce(parameter.grad)
    pairs=dict(value=(observed,expected[start:stop]),input_gradient=(local.grad,all_x.grad[start:stop]),
        weight_gradient=(sync.weight.grad,native.weight.grad),bias_gradient=(sync.bias.grad,native.bias.grad),
        running_mean=(sync.running_mean,native.running_mean),running_var=(sync.running_var,native.running_var))
    return dict(identities['fp32'],rank=rank,world_size=world,unequal_population=[3,5],amp_identity=identities['amp'],
        population_witnesses={n:V.comparison(a,b,1e-4,1e-5) for n,(a,b) in pairs.items()})

def gradients(ctx,device,rank,world):
    R=ctx.runtime;base,ddp,opt,scaler=R.fresh('candidate',device,world,trim=False)
    reference=ctx.model.build_model(trim=False,checkpointed=False).to(device)
    activate(base)
    reference.load_state_dict(base.state_dict());base.eval();reference.eval()
    active=set();cases=[]
    for n in (3,7):
        raw=R.fixed_batch(8,n);xs,y=R.tensors(raw,device)
        reference.zero_grad(set_to_none=True)
        logits=reference(*xs);loss=torch.nn.functional.cross_entropy(logits.float(),y);loss.backward()
        expected={name:p.grad.detach().clone() for name,p in reference.named_parameters()}
        base.zero_grad(set_to_none=True);local,truth=R.tensors(R.split_batch(raw,rank,world),device)
        pred=ddp(*local);torch.nn.functional.cross_entropy(pred.float(),truth).backward()
        value=V.comparison(pred,logits.chunk(world)[rank],2e-4,2e-5)
        derivatives={}
        for name,p in base.named_parameters():
            if p.grad is None:raise ValueError('Disconnected DDP tensor '+name)
            derivatives[name]=V.comparison(p.grad,expected[name],1e-3,2e-4)
            if bool(p.grad.count_nonzero()):active.add(name)
        cases.append(dict(n=n,value=value,gradients=derivatives))
    expected_names={n for n,_ in base.named_parameters()}
    if active!=expected_names:raise ValueError('Distributed active-gradient union incomplete')
    # Unequal sequence lengths and singleton rank graphs must not hang or omit parameters.
    multiplicities=[]
    for n in (1,1 if rank==0 else 9,17):
        local,truth=R.tensors(R.fixed_batch(4,n),device)
        R.step(base,ddp,opt,scaler,local,truth,len(multiplicities),world,amp=False)
        if any(p.grad is None for p in base.parameters()):raise ValueError('Unused singleton/unequal-rank tensor')
        multiplicities.append(n)
    return dict(passed=True,rank=rank,world_size=world,cases=cases,active_parameters=sorted(active),
        parameters=2358233,gradient_tensors=309,rank_multiplicities=multiplicities)

def learning(ctx,device,rank,world,*,_repeat=True,_raw_sink=None):
    R=ctx.runtime;base,ddp,opt,scaler=R.fresh('candidate',device,world,trim=False)
    initial={n:p.detach().clone() for n,p in base.named_parameters()};history=[];active=set();losses=[]
    xs,y=R.tensors(R.split_batch(fixtures.learning_batch(),rank,world),device)
    initial_scale=scaler.get_scale();initial_hash=R.parameter_digest(base);R.seed_everything(101+rank)
    with raw_capture(_raw_sink) as raw:
        for index in range(64):
            row=R.step(base,ddp,opt,scaler,xs,y,index,world,audit=index==0)
            mean=sum(R.gather(row['loss'],world))/world;row['global_loss']=mean;history.append(row)
            active.update(n for n,p in base.named_parameters() if p.grad is not None and bool(p.grad.isfinite().all()) and bool(p.grad.count_nonzero()))
            if not row['skipped']:losses.append(mean)
            if len(losses)==16:break
    changed={n for n,p in base.named_parameters() if not torch.equal(initial[n],p.detach())}
    if len(losses)!=16 or active!=set(initial) or not {n for n in initial if ctx.model.head_key(n) or '.state.' in n}<=changed or sum(losses[-4:])>=sum(losses[:4]):
        raise ValueError('Full DDP Ranger route/learning gate failed')
    proof=dict(passed=True,rank=rank,world_size=world,attempts=len(history),successful_updates=16,history=history,
        initial_scale=initial_scale,initial_lookahead=0,initial_growth_tracker=0,initial_parameter_sha256=initial_hash,
        active_parameters=sorted(active),changed_parameters=sorted(changed),initial_loss_mean=sum(losses[:4])/4,final_loss_mean=sum(losses[-4:])/4)
    if _repeat:
        S=ctx.restart;auth={'probe':'relational_template_gh200_fresh_repeat_v1'}
        private={k:torch.Generator().manual_seed(101+rank).get_state() for k in ('train','val')}
        def packet(b,o,s,p):
            state=ctx.engine.initial_state();state.update(step=p['attempts'],successful_updates=16,
                amp_skipped_steps=p['attempts']-16,train_batches_consumed=p['attempts'],
                exposure_train={'jets':20*p['attempts']})
            return S.snapshot(b,o,s,state,auth,loader_generators=private,world=world)
        expected=packet(base,opt,scaler,proof);reference_raw=R.gather(raw,world)
        other_raw={};again,ad,ao,asc,repeat=learning(ctx,device,rank,world,_repeat=False,_raw_sink=other_raw)
        observed=packet(again,ao,asc,repeat);errors={}
        with health_raw(R.gather(other_raw,world),reference_raw):S.compare(observed,expected,errors=errors)
        if repeat['initial_parameter_sha256']!=initial_hash or repeat['attempts']!=proof['attempts']:
            raise ValueError('Fresh DDP repeat initialization/attempt clock changed')
        for a,b in zip(repeat['history'],proof['history']):
            if any(a[k]!=b[k] for k in ('attempt','skipped','scale','growth_tracker','lookahead','learning_rate','exposure_counts')) or abs(a['global_loss']-b['global_loss'])>min(2e-4,1e-4+1e-5*abs(b['global_loss'])):
                raise ValueError('Fresh DDP repeat clocks/global CE differ')
        proof['fresh_repeat']=dict(passed=True,fresh_initializer=True,attempts=repeat['attempts'],successful_updates=16,
            initial_parameter_sha256=initial_hash,actual_health=observed['rank_states'][rank]['last_health'],
            reference_health=expected['rank_states'][rank]['last_health'],**errors)
        S.restore_rank(expected,base,rank)
        del again,ad,ao,asc
    return base,ddp,opt,scaler,proof

def continuation(ctx,base,ddp,opt,scaler,learned,device,rank,world,output):
    R=ctx.runtime;S=ctx.restart;E=ctx.engine
    state=E.initial_state();origin=learned['attempts']
    state.update(step=origin,successful_updates=16,amp_skipped_steps=origin-16,train_batches_consumed=origin,
        exposure_train={'jets':sum(r['exposure_counts']['jets'] for r in learned['history'])})
    auth={'probe':'relational_template_gh200_twelve_update_v1'}
    private={k:torch.Generator().manual_seed(101+rank).get_state() for k in ('train','val')}
    initial=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
    path=Path(output)/'initial.pt';R.root_call(lambda:atomic_torch_save(initial,path),rank,world)
    references=[];trials=[];reference_raw=None
    for label in ('uninterrupted','repeat','disk','resumed'):
        saved=R.all_call(lambda:trusted_load(path),world) if label in ('disk','resumed') else initial
        state=S.restore(saved,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
        S.exact_loaded(saved,base,opt,scaler,state,auth,private,world);rows=[];errors={};raw_observations={};paired_raw=None
        for i in range(12):
            if label=='resumed' and i==3:
                mid=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
                disk=Path(output)/'middle.pt';R.root_call(lambda:atomic_torch_save(mid,disk),rank,world)
                saved=R.all_call(lambda:trusted_load(disk),world)
                state=S.restore(saved,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
                S.exact_loaded(saved,base,opt,scaler,state,auth,private,world)
            raw=R.split_batch(R.fixed_batch(10,7+i%3),rank,world);xs,y=R.tensors(raw,device)
            with raw_capture(raw_observations):row=R.step(base,ddp,opt,scaler,xs,y,state['step'],world,audit=i==0)
            if i==0:
                paired_raw=R.gather(raw_observations,world)
                if label=='uninterrupted':reference_raw=paired_raw
            if row['skipped']:raise ValueError('Settled DDP restart skipped')
            state['step']+=1;state['successful_updates']+=1;state['train_batches_consumed']+=1
            state['exposure_train']['jets']+=row['exposure_counts']['jets']
            if i==3:
                base.eval()
                def diagnostic():
                    with torch.no_grad(),model_precision(base,device,training=False):
                        if not bool(base(*xs).isfinite().all()):raise ValueError('Nonfinite root-only diagnostic validation')
                R.root_call(diagnostic,rank,world)
            current=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
            if label=='uninterrupted':references.append((row['loss'],current))
            else:
                loss,expected=references[i]
                if abs(row['loss']-loss)>min(2e-4,1e-4+1e-5*abs(loss)):raise ValueError('DDP continuation CE bound')
                with health_raw(paired_raw,reference_raw):S.compare(current,expected,errors=errors)
            rows.append(dict(attempt=state['step'],loss=row['loss'],skipped=row['skipped'],lookahead=row['lookahead'],
                scale=row['scale'],growth_tracker=row['growth_tracker'],input_sha256=batch_fingerprint(raw)))
        trials.append(dict(trial=label,exact_restore=True,updates=rows,health=deepcopy(R.LAST_HEALTH),**errors))
    return dict(passed=True,rank=rank,world_size=world,updates=12,initial_attempt=origin,initial_successful_updates=16,
        full_state=True,root_validation_boundary=True,trials=trials)

def failures(ctx,device,rank,world):
    R=ctx.runtime;S=ctx.restart;base,model,opt,_=R.fresh('candidate',device,world,trim=False)
    scaler=torch.amp.GradScaler(device.type,enabled=True)
    xs,y=R.tensors(R.fixed_batch(4,7),device);cases=[]
    for kind in ('empty','nonfinite'):
        bad=[x.clone() for x in xs]
        if rank==0:
            if kind=='empty':bad[-1][0]=False
            else:bad[1][0,0,0]=float('nan')
        try:R.step(base,model,opt,scaler,bad,y,0,world)
        except (ValueError,RuntimeError):cases.append(kind)
        else:raise ValueError('Rank-local input failure was accepted')
    atom=base.mod.relational_template.atoms
    saved_atom=atom.detach().clone()
    if rank==0:
        with torch.no_grad():atom[0,0].zero_()
    try:R.step(base,model,opt,scaler,xs,y,0,world)
    except (ValueError,RuntimeError,FloatingPointError):cases.append('head_health')
    else:raise ValueError('Rank-local relational failure reached backward')
    finally:
        with torch.no_grad():atom.copy_(saved_atom)
    if any(p.grad is not None for p in base.parameters()):raise ValueError('Fatal health check performed backward')
    # The failed graph is disposable. In particular, a peer that completed
    # DDP forward may have prepared a reduction that must never be reused.
    del base,model,opt
    base,model,opt,_=R.fresh('candidate',device,world,trim=False)
    scaler=torch.amp.GradScaler(device.type,enabled=True)
    def failed_io():
        if rank==0:raise OSError('labelled rank-local I/O failure fixture')
    try:R.all_call(failed_io,world)
    except RuntimeError as error:
        if 'I/O failure fixture' not in str(error):raise
    else:raise ValueError('Rank-local I/O failure was not coordinated')
    # Populate real moments, then inject overflow on only one already-reduced rank.
    for index in range(64):
        row=R.step(base,model,opt,scaler,xs,y,index,world)
        if not row['skipped']:break
    else:raise ValueError('DDP scaler did not settle')
    before=S.cpu_copy(opt.state_dict());weights=S.cpu_copy(dict(base.named_parameters()));scale=scaler.get_scale();counter=opt.step_counter
    row=R.step(base,model,opt,scaler,xs,y,index+1,world,inject_overflow=True)
    S.compare(S.cpu_copy(opt.state_dict()),before,exact=True);S.compare(S.cpu_copy(dict(base.named_parameters())),weights,exact=True)
    if row['skipped']!=1 or row['scale']!=scale/2 or row['lookahead']!=counter:raise ValueError('Rank overflow was not a joint unchanged-state skip')
    # Confirm the same coordinated scaler/optimizer can make a successful
    # update after overflow, without silently resetting its state.
    for recovery in range(64):
        recovered=R.step(base,model,opt,scaler,xs,y,index+2+recovery,world)
        if not recovered['skipped']:break
    else:raise ValueError('No successful rank update after coordinated overflow')
    if recovered['lookahead']!=(counter+1)%6:raise ValueError('Recovery advanced wrong optimizer clock')
    stopped=R.STOP
    try:
        R.STOP=rank==0
        if not R.stopping(device,world):raise ValueError('Rank stop did not propagate')
    finally:R.STOP=stopped
    return dict(passed=True,rank=rank,world_size=world,rejected=cases,coordinated_stop=True,
        coordinated_overflow=True,optimizer_exact=True,weights_exact=True,initial_scale=scale,final_scale=row['scale'],
        lookahead_before=counter,lookahead_after=row['lookahead'],success_after=True,rank_local_io=True)
