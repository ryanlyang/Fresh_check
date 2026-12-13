"""Independent model proofs plus actual distributed gradients/learning/restart."""
from copy import deepcopy
from pathlib import Path
import torch
from part_ev_particle_field import verification as V,fixtures
from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load,capture_rank_state,restore_rank_state
from part_ev_screen.data import batch_fingerprint
from part_ev_screen.precision import model_precision
from part_ev_particle_field.health import compare_observations
from part_ev_particle_field.observations import raw_capture
from .restart import health_raw
from .config import DDP_GRADIENT_CASES

def activate(base):return None  # Excite phase routes with fixture geometry, not parameter mutation.

def independent(device,rank,world,R,*,output,spec,gpu,job_id):
    from part_ev_particle_field.amp_policy import binding
    identity=binding(spec,platform='sporc',rank=rank,job_id=job_id,gpu=gpu)
    math=R.root_call(lambda:V.math_checks(),rank,world)
    from part_ev_particle_field.forward_policy import binding as forward_binding
    from part_ev_particle_field.forward_verification import qualify
    fresh_identity=forward_binding(spec,platform='sporc',rank=rank,job_id=job_id,gpu=gpu)
    result=dict(math=math)
    for key,fn in [('forward_qualification',lambda:qualify(device,root=output,identity=fresh_identity,linears=spec['linear_inventories']['candidate'])),('active_fp32',lambda:V.active(device)),('active_amp',lambda:V.active(device,amp=True,packet_root=output,identity=identity)),
                   ('execution',lambda:V.execution(device)),('failures',lambda:V.failures(device))]:
        row=R.all_call(fn,world)
        def label(value):
            if isinstance(value,dict):
                for name,item in value.items():
                    if name=='execution' and item=='gh200':value[name]='actual_A100_local'
                    else:label(item)
            elif isinstance(value,list):
                for item in value:label(item)
        label(row)
        result[key]=row
    return dict(rank=rank,device=torch.cuda.get_device_name(device),checks=result)

def gradient_fixture(n,geometry):
    """Keep the original inputs; vary only angles for nondegenerate coverage."""
    from part_ev_gpu_scaling.benchmark import fixed_batch as original_fixture
    from part_ev_particle_field.runtime import fixed_batch as angular_fixture
    if (geometry,n) not in DDP_GRADIENT_CASES:raise ValueError('Unknown distributed gradient fixture')
    raw=original_fixture(8,n)
    if geometry=='distinct_angles':raw[0]['pf_points']=angular_fixture(8,n)[0]['pf_points']
    return raw


def gradients(ctx,device,rank,world):
    R=ctx.runtime;base,ddp,opt,scaler=R.fresh('candidate',device,world,trim=False)
    reference=ctx.model.build_model(trim=False,checkpointed=False).to(device)
    reference.load_state_dict(base.state_dict());base.eval();reference.eval()
    active=set();angular_active=set();cases=[]
    for geometry,n in DDP_GRADIENT_CASES:
        raw=gradient_fixture(n,geometry);xs,y=R.tensors(raw,device)
        reference.zero_grad(set_to_none=True)
        logits=reference(*xs);loss=torch.nn.functional.cross_entropy(logits.float(),y);loss.backward()
        expected={}
        for name,p in reference.named_parameters():
            if p.grad is None:raise ValueError('Disconnected serial tensor '+name)
            expected[name]=p.grad.detach().clone()
        local_raw=R.split_batch(raw,rank,world)
        base.zero_grad(set_to_none=True);local,truth=R.tensors(local_raw,device)
        pred=ddp(*local);torch.nn.functional.cross_entropy(pred.float(),truth).backward()
        value=V.comparison(pred,logits.chunk(world)[rank],2e-5,2e-6)
        derivatives={};case_active=set()
        for name,p in base.named_parameters():
            if p.grad is None:raise ValueError('Disconnected DDP tensor '+name)
            derivatives[name]=V.comparison(p.grad,expected[name],2e-4,2e-5)
            if bool(p.grad.count_nonzero()):case_active.add(name)
        active.update(case_active)
        if geometry=='distinct_angles':angular_active.update(case_active)
        cases.append(dict(n=n,geometry=geometry,value=value,gradients=derivatives,
            active_parameters=sorted(case_active),global_input_sha256=batch_fingerprint(raw),local_input_sha256=batch_fingerprint(local_raw)))
    expected_names={n for n,_ in base.named_parameters()}
    if active!=expected_names or angular_active!=expected_names:
        raise ValueError('Distributed active-gradient union incomplete: '+str(dict(rank=rank,
            missing=sorted(expected_names-active),missing_with_distinct_angles=sorted(expected_names-angular_active))))
    # Unequal sequence lengths and singleton rank graphs must not hang or omit parameters.
    multiplicities=[]
    for n in (1,1 if rank==0 else 9,17):
        local,truth=R.tensors(R.fixed_batch(4,n),device)
        R.step(base,ddp,opt,scaler,local,truth,len(multiplicities),world,amp=False)
        if any(p.grad is None for p in base.parameters()):raise ValueError('Unused singleton/unequal-rank tensor')
        multiplicities.append(n)
    return dict(passed=True,rank=rank,world_size=world,cases=cases,active_parameters=sorted(active),
        parameters=2458763,gradient_tensors=227,rank_multiplicities=multiplicities)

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
    if len(losses)!=16 or active!=set(initial) or changed!=set(initial) or sum(losses[-4:])>=sum(losses[:4]):
        raise ValueError('Full DDP Ranger route/learning gate failed')
    proof=dict(passed=True,rank=rank,world_size=world,attempts=len(history),successful_updates=16,history=history,
        initial_scale=initial_scale,initial_lookahead=0,initial_growth_tracker=0,initial_parameter_sha256=initial_hash,
        active_parameters=sorted(active),changed_parameters=sorted(changed),initial_loss_mean=sum(losses[:4])/4,final_loss_mean=sum(losses[-4:])/4)
    if _repeat:
        S=ctx.restart;auth={'probe':'particle_field_sporc_fresh_repeat_v1'}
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
    auth={'probe':'particle_field_sporc_twelve_update_v1'}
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
    before=S.cpu_copy(opt.state_dict());weights=S.cpu_copy(base.state_dict());scale=scaler.get_scale();counter=opt.step_counter
    row=R.step(base,model,opt,scaler,xs,y,index+1,world,inject_overflow=True)
    S.compare(S.cpu_copy(opt.state_dict()),before,exact=True);S.compare(S.cpu_copy(base.state_dict()),weights,exact=True)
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
