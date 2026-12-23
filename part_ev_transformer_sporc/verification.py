"""Independent source mathematics plus two-rank operator and trajectory proofs."""
from contextlib import contextmanager,nullcontext
from copy import deepcopy
from pathlib import Path
import torch
from part_ev_screen.precision import model_precision
from part_ev_screen.data import batch_fingerprint
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
from .context import context
from . import proofs as Q

def math_checks(*args,**kwargs):return context().source('verification').math_checks(*args,**kwargs)

def activate(model):
    # Only mathematical stress/gradient fixtures use a nonzero diagnostic clone;
    # production and learnability probes always use the fresh native initializer.
    helper=getattr(context().source('model'),'nonzero_clone',None)
    if helper is not None:helper(model,618)

def independent(device,rank,world,R,*,output,spec,gpu,job_id):
    ctx=context();V=ctx.source('verification');E=ctx.source('evidence')
    root=Path(output)/f'probes/local_rank{rank}'
    result={}
    result['math']=R.all_call(lambda:V.math_checks(packet_root=root),world)
    R.all_call(lambda:E.validate_math(result['math'],packet_root=root),world)
    probe_options=dict(fp16_probe_loss_scale=ctx.C.AMP_GRADIENT_POLICY['fp16_probe_loss_scale']) if ctx.C.METHOD=='mixed_orthogonal' else {}
    geometry_options={}
    if getattr(ctx.C,'GEOMETRY_POLICY',None) is not None:
        from part_ev_native_geometry.policy import proof_binding
        geometry_options=dict(geometry_policy=ctx.C.GEOMETRY_POLICY,
            identity=proof_binding(spec,job_id,rank,gpu,ctx.C.SOURCE_PACKAGE))
        from part_ev_native_geometry import bank
        result['geometry_bank']=R.all_call(lambda:bank.collect(ctx.source('fixtures'),V.geometry,device,
            root=root,packets=ctx.source('packets'),version=ctx.C.GEOMETRY_POLICY,binding=geometry_options['identity']),world)
    result['active_amp']=R.all_call(lambda:V.active(device,amp=True,packet_root=root,**probe_options,**geometry_options),world)
    result['active_fp32']=dict(result['active_amp'],amp=False)
    result['execution']=R.all_call(lambda:V.execution(device,packet_root=root,shared_ref=result['active_amp']['shared_state']),world)
    result['active_amp']['shared_state']=result['execution']['packet'];result['active_fp32']['shared_state']=result['execution']['packet']
    structural_options=dict(geometry_options)
    if getattr(ctx.C,'MASS_POLICY',None) is not None:
        from part_ev_native_geometry.policy import proof_binding
        structural_options.update(mass_policy=ctx.C.MASS_POLICY,
            identity=proof_binding(spec,job_id,rank,gpu,ctx.C.SOURCE_PACKAGE))
    for label,fn in (
        ('failures',lambda:V.failures(device,packet_root=root,**structural_options)),):
        result[label]=R.all_call(fn,world)
    def label_hardware(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key=='execution' and item=='gh200':value[key]='actual_A100_rank_local'
                else:label_hardware(item)
        elif isinstance(value,list):
            for item in value:label_hardware(item)
    label_hardware(result)
    return dict(rank=rank,world_size=world,gpu=gpu,job_id=job_id,source_package=ctx.C.SOURCE_PACKAGE,
        root=f'probes/local_rank{rank}',checks=result,hardware='actual_two_A100_rank_local_source_proofs')

@contextmanager
def geometry(model,raw):
    """Freeze identical native FP32 geometry for serial and rank-local oracles."""
    V=context().source('verification');values=V.values(raw,torch.device('cpu'))
    if hasattr(model,'stages'):
        geo=context().source('pairs').PairEncoder.geometry(values[2],values[3][:,0])
        original=model.pair.geometry
        model.pair.geometry=lambda vectors,valid:tuple(
            x.to(vectors.device) if isinstance(x,torch.Tensor) else tuple(t.to(vectors.device) for t in x) if isinstance(x,tuple) else x for x in geo)
        try:yield
        finally:model.pair.geometry=original
    else:
        with V.fixed_geometry(model,V.geometry(values[2])):yield

def gradients(ctx,device,rank,world,*,output):
    R=ctx.runtime;base,ddp,opt,scaler=R.fresh('candidate',device,world,trim=False)
    reference=ctx.model.build_model(trim=False,checkpointed=False).to(device)
    activate(base);reference.load_state_dict(base.state_dict());base.eval();reference.eval()
    active=set();cases=[]
    for n in (3,7,128):
        raw=ctx.source('fixtures').batch(8,n,seed=618,counts=[n]*8)
        local_raw=R.split_batch(raw,rank,world)
        xs,y=R.tensors(raw,device);local,truth=R.tensors(local_raw,device)
        state=ctx.restart.cpu_copy(reference.state_dict());reference.zero_grad(set_to_none=True)
        with geometry(reference,raw):
            logits=reference(*xs);torch.nn.functional.cross_entropy(logits.float(),y).backward()
        expected={name:p.grad.detach().cpu().clone() for name,p in reference.named_parameters() if p.grad is not None}
        base.zero_grad(set_to_none=True)
        with geometry(base,local_raw):
            pred=ddp(*local);torch.nn.functional.cross_entropy(pred.float(),truth).backward()
        observed={name:p.grad.detach().cpu().clone() for name,p in base.named_parameters() if p.grad is not None}
        if expected.keys()!=dict(base.named_parameters()).keys() or observed.keys()!=expected.keys():raise ValueError('Disconnected distributed parameter')
        close=ctx.source('packets').close
        close(pred,logits.chunk(world)[rank],rtol=2e-5,atol=2e-6)
        for name in expected:
            close(observed[name],expected[name],rtol=2e-4,atol=2e-5)
            if bool(observed[name].count_nonzero()):active.add(name)
        packet=dict(state=state,global_input=raw,rank_input=local_raw,reference_logits=logits.detach(),actual_logits=pred.detach(),
            reference_gradients=expected,actual_gradients=observed,rank=rank,world_size=world,n=n)
        cases.append(Q.save(output,f'probes/distributed/grad_rank{rank}_n{n}.pt',packet))
    if active!=set(dict(base.named_parameters())):raise ValueError('Distributed active-path union incomplete')
    ctx.model.close(reference);ctx.model.close(base)
    return dict(passed=True,rank=rank,world_size=world,cases=cases,active=sorted(active),gradient_tensors=len(active))

def normalization(ctx,device,rank,world,*,output):
    """Unequal populations: global weighted BN, gradients and running buffers."""
    from part_ev_transformer_sporc.normalization import DistributedBatchNorm1d,CPUEquationBatchNorm1d
    generator=torch.Generator().manual_seed(617)
    arrays=[torch.randn(1,3,5,generator=generator),torch.randn(1,3,9,generator=generator)]
    x=arrays[rank].to(device).detach().clone().requires_grad_();all_x=torch.cat(arrays,2).to(device).detach().requires_grad_()
    cls=DistributedBatchNorm1d if device.type=='cuda' else CPUEquationBatchNorm1d
    module=cls(3).to(device);reference=torch.nn.BatchNorm1d(3).to(device)
    reference.load_state_dict(module.state_dict());a=module(x);b=reference(all_x)
    # Local objective divided by the GLOBAL observation count, and native
    # affine gradients are explicitly summed just as DDP+local objectives do.
    coefficients=torch.linspace(-.7,1.1,all_x.numel(),device=device).reshape_as(all_x)
    start=0 if rank==0 else arrays[0].shape[2];stop=start+x.shape[2]
    ((a*coefficients[:,:,start:stop]+.13*a.square()).sum()/all_x.numel()).backward()
    (b*coefficients+.13*b.square()).mean().backward()
    for p in module.parameters():torch.distributed.all_reduce(p.grad)
    close=ctx.source('packets').close
    for value,target in ((a,b[:,:,start:stop]),(x.grad,all_x.grad[:,:,start:stop])):
        close(value,target,rtol=2e-4,atol=2e-5)
    for (name,p),(_,q) in zip(module.named_parameters(),reference.named_parameters()):close(p.grad,q.grad,rtol=2e-4,atol=2e-5)
    for name,value in module.named_buffers():close(value,dict(reference.named_buffers())[name],rtol=2e-4,atol=2e-5)
    packet=dict(inputs=arrays,rank=rank,actual=a.detach(),reference=b.detach(),input_gradient=x.grad,
        reference_input_gradient=all_x.grad,gradients={n:p.grad for n,p in module.named_parameters()},
        reference_gradients={n:p.grad for n,p in reference.named_parameters()},state=module.state_dict(),reference_state=reference.state_dict())
    return dict(passed=True,rank=rank,world_size=world,execution='CUDA_native_SyncBatchNorm' if device.type=='cuda' else 'CPU_Gloo_equation_emulation',
        packet=Q.save(output,f'probes/distributed/bn_rank{rank}.pt',packet))

def learning(ctx,device,rank,world,*,output,_repeat=True):
    R=ctx.runtime;base,ddp,opt,scaler=R.fresh('candidate',device,world,trim=False)
    if device.type=='cpu':scaler=torch.amp.GradScaler('cpu',enabled=True)
    raw=ctx.source('fixtures').learning_batch();local=R.split_batch(raw,rank,world)
    xs,y=R.tensors(local,device);initial=ctx.restart.cpu_copy(base.state_dict());history=[];active=set()
    initial_hash=R.parameter_digest(base);initial_scale=scaler.get_scale();R.seed_everything(101+rank)
    def loss():
        base.eval()
        with torch.no_grad(),model_precision(base,device,training=False):result=torch.nn.functional.cross_entropy(base(*xs).float(),y)
        return sum(R.gather(float(result),world))/world
    successes=0
    for i in range(64):
        row=R.step(base,ddp,opt,scaler,xs,y,i,world,audit=i==0)
        row['global_loss']=sum(R.gather(row['loss'],world))/world;history.append(row)
        active.update(n for n,p in base.named_parameters() if p.grad is not None and bool(p.grad.isfinite().all()) and bool(p.grad.count_nonzero()))
        successes+=1-row['skipped']
        if successes==16:break
    final_loss=loss()
    # Compare initial and final parameters under the SAME final BN buffers.
    final=ctx.restart.cpu_copy(base.state_dict())
    with torch.no_grad():
        for name,p in base.named_parameters():p.copy_(initial[name].to(p))
    initial_loss=loss();base.load_state_dict(final)
    changed={n for n,p in base.named_parameters() if not torch.equal(initial[n],p.detach().cpu())}
    if successes!=16 or active!=set(dict(base.named_parameters())) or final_loss>.99*initial_loss:
        raise ValueError('Fresh distributed CE learning gate '+str(dict(method=ctx.C.METHOD,rank=rank,successes=successes,
            initial_loss=initial_loss,final_loss=final_loss,missing_active=sorted(set(dict(base.named_parameters()))-active),
            unchanged=sorted(set(dict(base.named_parameters()))-changed))))
    state=ctx.engine.initial_state();state.update(step=len(history),successful_updates=16,amp_skipped_steps=len(history)-16,
        train_batches_consumed=len(history),exposure_train={'jets':len(raw[1]['_label_'])*len(history)})
    private={key:torch.Generator().manual_seed(101+rank).get_state() for key in ('train','val')}
    payload=ctx.restart.snapshot(base,opt,scaler,state,{'probe':'distributed_learning'},loader_generators=private,world=world)
    label='initial' if _repeat else 'repeat'
    # The complete state is shared by both reports; only rank0 writes it.
    ref=R.root_call(lambda:Q.save(output,f'probes/distributed/learning_{label}.pt',payload),rank,world)
    proof=dict(passed=True,rank=rank,world_size=world,attempts=len(history),successful_updates=16,history=history,
        initial_scale=initial_scale,initial_lookahead=0,initial_growth_tracker=0,initial_parameter_sha256=initial_hash,
        active_parameters=sorted(active),changed_parameters=sorted(changed),initial_loss_mean=initial_loss,final_loss_mean=final_loss,state=ref)
    if rank==0:R.log('distributed_learning',method=ctx.C.METHOD,trial=label,attempts=len(history),successes=16,initial_loss=initial_loss,final_loss=final_loss)
    if _repeat:
        other,other_ddp,other_opt,other_scaler,repeat=learning(ctx,device,rank,world,output=output,_repeat=False)
        repeated=R.all_call(lambda:Q.load(output,repeat['state']),world)
        ctx.restart.compare(repeated,payload)
        if repeat['attempts']!=len(history):raise ValueError('Fresh repeat attempted clock changed')
        proof['fresh_repeat']=dict(passed=True,state=repeat['state'])
        ctx.model.close(other);del other,other_ddp,other_opt,other_scaler
        ctx.restart.restore_rank(payload,base,rank)
    # Raw sampled tensors remain in the authenticated complete state; JSON
    # contains only their bounded identity, never tensor representations.
    for row in history:row.pop('diagnostics',None)
    return base,ddp,opt,scaler,proof

def continuation(ctx,base,ddp,opt,scaler,learned,device,rank,world,output):
    R=ctx.runtime;S=ctx.restart;root=Path(output).parents[1]
    initial=R.all_call(lambda:Q.load(root,learned['state']),world);auth={'probe':'distributed_learning'}
    trials=[];references=[]
    for label in ('uninterrupted','repeat','disk','resumed','overflow','overflow_resumed','overflow_resumed_again'):
        saved=R.all_call(lambda:Q.load(root,learned['state']),world)
        if label=='uninterrupted':
            # Keep the actual learned model/optimizer/scaler alive. Restoring
            # the baseline too would hide omitted optimizer runtime state.
            state=deepcopy(initial['state'])
        else:
            if label in ('disk','resumed','overflow_resumed','overflow_resumed_again'):
                base,ddp,opt,scaler=R.fresh('candidate',device,world,trim=False)
                if device.type=='cpu':scaler=torch.amp.GradScaler('cpu',enabled=True)
            state=S.restore(saved,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
        private=saved['rank_states'][rank]['loader_generators'];S.exact_loaded(saved,base,opt,scaler,state,auth,private,world)
        records=[];successes=0
        for i in range(64):
            if label in ('resumed','overflow_resumed','overflow_resumed_again') and successes==3 and not any(r.get('restored') for r in records):
                mid=R.all_call(lambda:Q.load(root,records[-1]['state']),world)
                state=S.restore(mid,base,opt,scaler,auth,rank=rank,world=world,apply_rng=True)
                S.exact_loaded(mid,base,opt,scaler,state,auth,private,world)
                records[-1]['restored']=True
            raw=R.split_batch(R.fixed_batch(10,7+successes%3),rank,world);xs,y=R.tensors(raw,device)
            row=R.step(base,ddp,opt,scaler,xs,y,state['step'],world,audit=i==0,
                inject_overflow=label.startswith('overflow') and i==0)
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped'];state['successful_updates']+=1-row['skipped']
            state['exposure_train']['jets']+=row['exposure_counts']['jets'];successes+=1-row['skipped']
            if successes==4 and not row['skipped']:
                base.eval()
                def validate_boundary():
                    with torch.no_grad(),model_precision(base,device,training=False):
                        if not bool(base(*xs).isfinite().all()):raise ValueError('Nonfinite continuation validation boundary')
                R.root_call(validate_boundary,rank,world)
                state['probe_validation_batches']=state.get('probe_validation_batches',0)+1
            current=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=world)
            ref=R.root_call(lambda:Q.save(root,f'probes/distributed/restart_{label}_{i:02d}.pt',current),rank,world)
            records.append(dict(attempt=state['step'],loss=row['loss'],scale=row['scale'],growth_tracker=row['growth_tracker'],lookahead=row['lookahead'],skipped=row['skipped'],
                successes=successes,input_sha256=batch_fingerprint(raw),state=ref))
            if successes==12:break
        if successes!=12:raise ValueError('Twelve actual successful continuation updates required')
        trials.append(dict(trial=label,records=records,successes=successes,exact_restore=True))
        if rank==0:R.log('distributed_restart_trial',method=ctx.C.METHOD,trial=label,attempts=len(records),successes=successes)
    proof=dict(passed=True,rank=rank,world_size=world,origin=learned['state'],trials=trials,authority=auth)
    from .evidence import validate_continuation
    validate_continuation(proof,root,ctx=ctx,cuda_bytes=torch.cuda.get_rng_state(device).numel() if device.type=='cuda' else None)
    return proof

def failures(ctx,device,rank,world,*,output):
    R=ctx.runtime;S=ctx.restart;base,model,opt,scaler=R.fresh('candidate',device,world,trim=False)
    scaler=torch.amp.GradScaler(device.type,enabled=True);xs,y=R.tensors(R.fixed_batch(4,7),device);rejected=[]
    for kind in ('empty','nonfinite'):
        bad=[x.clone() for x in xs]
        if rank==0:
            if kind=='empty':bad[-1][0]=False
            else:bad[1][0,0,0]=float('nan')
        try:R.step(base,model,opt,scaler,bad,y,0,world)
        except (ValueError,RuntimeError):rejected.append(kind)
        else:raise ValueError('Rank-local malformed input admitted')
    def failed_io():
        if rank==0:raise OSError('rank-local I/O fixture')
    try:R.all_call(failed_io,world)
    except RuntimeError:pass
    else:raise ValueError('Rank-local I/O failure not propagated')
    before=S.cpu_copy(opt.state_dict());weights=S.cpu_copy(dict(base.named_parameters()));scale=scaler.get_scale()
    row=R.step(base,model,opt,scaler,xs,y,0,world,inject_overflow=True)
    S.compare(S.cpu_copy(opt.state_dict()),before,exact=True);S.compare(S.cpu_copy(dict(base.named_parameters())),weights,exact=True)
    if row['skipped']!=1 or row['scale']!=scale/2:raise ValueError('One-rank overflow did not skip both')
    before_bn=[int(m.num_batches_tracked) for m in base.modules() if isinstance(m,torch.nn.BatchNorm1d)]
    for attempt in range(1,65):
        recovered=R.step(base,model,opt,scaler,xs,y,attempt,world)
        if not recovered['skipped']:break
    else:raise ValueError('No successful update after joint overflow')
    if recovered['lookahead']!=1:raise ValueError('Joint recovery advanced the wrong Ranger counter')
    previous_stop=R.STOP
    try:
        R.STOP=rank==0
        if not R.stopping(device,world):raise ValueError('Rank-local stop did not propagate')
    finally:R.STOP=previous_stop
    return dict(passed=True,rank=rank,world_size=world,rejected=rejected,coordinated_overflow=True,rank_local_io=True,
        optimizer_exact=True,parameters_exact=True,bn_attempts=before_bn,coordinated_stop=True,success_after=True)
