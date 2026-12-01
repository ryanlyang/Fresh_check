"""Disposable target-device mechanism, math, DDP and learning gates."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from . import runtime as R
from .model import build_model
from .routing import DepthRouting,native_change
from . import oracles
from .config import PARITY,IDENTITY_POLICY
from .restart import compare
from part_ev_state_compare.model import state_branches
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision

def close(a,b,*,gradient=False,amp=False,ddp=False):
    if ddp:rtol=PARITY['ddp_gradient_rtol' if gradient else 'ddp_forward_rtol'];atol=PARITY['ddp_atol']
    elif amp:rtol=PARITY['amp_gradient_rtol' if gradient else 'amp_forward_rtol'];atol=PARITY['amp_gradient_atol' if gradient else 'amp_forward_atol']
    else:rtol=PARITY['gradient_rtol' if gradient else 'forward_rtol'];atol=PARITY['gradient_atol' if gradient else 'forward_atol']
    torch.testing.assert_close(a,b,rtol=rtol,atol=atol)

def activate(base):
    with torch.no_grad():
        for branch in state_branches(base):branch.output.normal_(std=.02)
        if hasattr(base.mod,'depth_routing'):
            for c in base.mod.depth_routing.consumers:c.output.weight.normal_(std=.02)

def dropout_off(base):
    for m in base.modules():
        if isinstance(m,nn.Dropout):m.p=0.
        if isinstance(getattr(m,'dropout',None),float):m.dropout=0.

def oracle(device):
    """Compare all source/consumer/input parameter gradients in FP64."""
    records=[]
    for groups in (1,2,3):
        router=DepthRouting().to(device).double()
        with torch.no_grad():
            for c in router.consumers:c.output.weight.normal_(std=.04)
        consumer=router.consumers[2*groups-2]
        valid=torch.tensor([[1,0,1],[0,1,0]],device=device,dtype=torch.bool)
        h=torch.randn(2,3,128,device=device,dtype=torch.float64,requires_grad=True)
        deltas=[torch.randn_like(h,requires_grad=True) for _ in range(groups)]
        actual=[];expected=[]
        for d in deltas:
            k,v,health=router.source(d,valid);actual.append(oracles.SourceEntry(k,v))
            expected.append(oracles.encode(router.source,d,valid))
            if not health:raise ValueError('Unhealthy oracle fixture')
        args=(h,valid,router.identities,*(t for entry in actual for t in entry))
        out,health=consumer(*args)
        ref=oracles.consume(consumer,h,valid,router.identities,expected)
        torch.testing.assert_close(out,ref,rtol=1e-9,atol=1e-10)
        params=(h,*deltas,router.identities,*router.source.parameters(),*consumer.parameters())
        ga=torch.autograd.grad(out.square().mean(),params,retain_graph=True)
        ge=torch.autograd.grad(ref.square().mean(),params)
        for a,b in zip(ga,ge):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
        if not health:raise ValueError('Unhealthy consumer')
        zeros=[torch.zeros_like(d) for d in deltas]
        entries=[oracles.SourceEntry(*router.source(d,valid)[:2]) for d in zeros]
        zero,_=consumer(h,valid,router.identities,*(t for e in entries for t in e))
        torch.testing.assert_close(zero,h,rtol=0,atol=0)
        records.append(groups)
    return dict(passed=True,precision='fp64',groups=records,independent_loops=True,
        source_and_consumer=True,gradients=True,zero_sources=True)

def history(device):
    """Independent nonzero cast-input recurrence and endpoint-gradient oracle."""
    traces=[]
    for dtype in (torch.float64,torch.float16):
        start=torch.tensor([[[.331,1.047]]],device=device,dtype=dtype,requires_grad=True)
        # native_change has a layout contract, not a hardcoded feature width.
        valid=torch.ones(1,1,device=device,dtype=torch.bool)
        current=start;changes=[];injections=[];groups=[];states=[start];inputs=[]
        for i in range(1,7):
            actual=current if i<=2 else (current.to(torch.float64 if dtype==torch.float64 else torch.float32)+.0193*i).to(dtype)
            output=actual*(1+i*.01)+.031*i
            delta=native_change(actual,output,valid)
            expected=output.transpose(0,1).to(delta.dtype)-actual.transpose(0,1).to(delta.dtype)
            torch.testing.assert_close(delta,expected,rtol=0,atol=0)
            changes.append(delta)
            injections.append(actual.double()-current.double());inputs.append(actual);current=output;states.append(output)
            if i%2==0:groups.append(changes[-2]+changes[-1])
        boundary=states[4].double()-states[2].double()
        native_group=((states[3].double()-inputs[2].double())+(states[4].double()-inputs[3].double()))
        torch.testing.assert_close(boundary,native_group+injections[2]+injections[3],rtol=1e-12,atol=1e-12)
        if torch.equal(boundary,native_group):raise ValueError('Toy cannot distinguish routing echoes')
        grad=torch.autograd.grad(sum(g.sum() for g in groups),start,retain_graph=True)[0]
        ref=torch.autograd.grad(sum(d.sum() for d in changes),start)[0]
        torch.testing.assert_close(grad,ref,rtol=0,atol=0)
        x=torch.randn(3,2,128,device=device,dtype=torch.float64,requires_grad=True)
        m=torch.ones(2,3,device=device,dtype=torch.bool)
        identity=native_change(x,x,m)
        if torch.autograd.grad(identity.sum(),x)[0].count_nonzero():raise ValueError('Input endpoint detached')
        traces.append(str(dtype))
    return dict(passed=True,dtypes=traces,actual_cast_input=True,endpoint_gradients=True,
        direct_copy_excluded=True,groups=3,consumers=6)

def initial_identity(device,rank,world,*,amp=False):
    control,_,_,_=R.fresh('control',device,world,trim=True)
    initial_rng=capture_rank_state(control)
    candidate,_,_,_=R.fresh('routing',device,world,trim=True)
    compare(capture_rank_state(candidate),initial_rng,exact=True)
    original=control.state_dict()
    inventory=state_inventory(control)
    if state_inventory(candidate,original)!=inventory:raise ValueError('Shared identity inventory changed')
    shared=lambda base:{n:t for n,t in base.state_dict().items() if n in original}
    exact_state(shared(candidate),original,inventory)
    with torch.no_grad():
        for s in state_branches(control):s.output.normal_(std=.02)
    state=candidate.state_dict();state.update(control.state_dict());candidate.load_state_dict(state,strict=True)
    exact_state(shared(candidate),shared(control),inventory)
    values,y=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device)
    modules={'trimmer':candidate.mod.trimmer,'embedding':candidate.mod.embed,
        'pairs':candidate.mod.pair_embed,'classifier':candidate.mod.fc}
    modules.update({f'particle_{i}':b for i,b in enumerate(candidate.mod.blocks)})
    modules.update({f'class_{i}':b for i,b in enumerate(candidate.mod.cls_blocks)})
    counts={};handles=[];records=[]
    def count(name):
        def callback(*_):counts[name]=counts.get(name,0)+1
        return callback
    for name,m in modules.items():handles.append(m.register_forward_hook(count(name)))
    for base in (control,candidate):base.train();base.mod.trimmer._counter=5
    try:
        for base in (control,candidate):
            R.seed_everything(601+rank)
            base.zero_grad(set_to_none=True)
            with model_precision(base,device,training=amp):pred=base(*values);loss=F.cross_entropy(pred.float(),y)
            loss.backward()
            records.append((pred.detach(),{n:p.grad.detach().clone() for n,p in base.named_parameters() if n in original},
                capture_rank_state(base),{n:t.detach().clone() for n,t in base.state_dict().items() if n in original}))
        close(records[1][0],records[0][0],amp=amp)
        for n,a in records[0][1].items():close(records[1][1][n],a,gradient=True,amp=amp)
        compare(records[1][2],records[0][2],exact=True)
        state_evidence=post_forward_state(records[1][3],records[0][3],inventory,IDENTITY_POLICY)
        if counts!={n:1 for n in modules}:raise ValueError('Native call order/count changed')
    finally:
        for h in handles:h.remove()
    return dict(passed=True,amp=amp,native_pipeline=counts,initial_state_exact=True,copied_state_exact=True,
        post_forward_state=state_evidence,
        rng_exact=True,nonzero_state=True,native_gradients=True)

def active_parity(arm,device,rank,world,*,amp=False):
    fast,_,_,_=R.fresh(arm,device,world,trim=False);activate(fast)
    slow=copy.deepcopy(fast)
    if arm=='routing':slow.mod.__class__=oracles.OracleTransformer
    values,_=R.tensors(R.split_batch(R.fixed_batch(4,3),rank,world),device)
    rows=[]
    for base in (slow,fast):
        base.train();base.zero_grad(set_to_none=True);R.seed_everything(75+rank)
        with model_precision(base,device,training=amp):pred=base(*values);loss=pred.float().square().mean()
        loss.backward();rows.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
    close(rows[1][0],rows[0][0],amp=amp)
    for n,p in rows[1][1].items():
        if p is None or not torch.isfinite(p).all():raise ValueError('Missing/nonfinite gradient: '+n)
        close(p,rows[0][1][n],gradient=True,amp=amp)
    if fast._state_pair_cache.stem is not None or fast.mod.pair_embed._trimmed_mask is not None:
        raise ValueError('Leaked native cache')
    return dict(passed=True,amp=amp,gradients=len(rows[1][1]),checkpoint_backward=True,
        dense_active_reference=True,source_gradients=True)

def distributed(arm,device,rank,world):
    if world!=2:raise ValueError('Actual two-rank admission required')
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    # Same activation on both ranks BEFORE forming the reference state.
    R.seed_everything(155);activate(base);dropout_off(base)
    R.seed_everything(101);reference=build_model(arm,trim=False).to(device)
    reference.load_state_dict(base.state_dict());dropout_off(reference);reference.train()
    batch=R.fixed_batch(8,13);values,y=R.tensors(batch,device)
    with model_precision(reference,device,training=False):
        expected=reference(*values);F.cross_entropy(expected,y).backward()
    values,y=R.tensors(R.split_batch(batch,rank,world),device);base.train()
    with model_precision(base,device,training=False):actual=model(*values);F.cross_entropy(actual,y).backward()
    close(actual,expected[rank*4:(rank+1)*4],ddp=True)
    for n,p in base.named_parameters():close(p.grad,dict(reference.named_parameters())[n].grad,gradient=True,ddp=True)
    for n in (1,1 if rank==0 else 9):
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,n),rank,world),device)
        R.step(base,model,opt,scaler,values,y,0,world,amp=False)
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in base.parameters()):
            raise ValueError('Degenerate rank lost graph connectivity')
    return dict(passed=True,world_size=world,global_events=8,fp32=True,dropout=False,
        one_particle=True,unequal_lengths=True,find_unused_parameters=False)

def learning(arm,device,rank,world):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    before={n:p.detach().clone() for n,p in base.named_parameters() if 'depth_routing' in n}
    history=[];successes=0;initial_scale=scaler.get_scale();initial_lookahead=opt.step_counter
    for attempt in range(32):
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,7+attempt%3),rank,world),device)
        result=R.step(base,model,opt,scaler,values,y,attempt,world)
        history.append(dict(attempt=attempt+1,**{k:v for k,v in result.items() if k not in ('precision','mechanism')}))
        successes+=1-result['skipped']
        if successes==16:break
    if successes!=16:raise ValueError('Sixteen Ranger updates did not settle within 32 attempts')
    changes={}
    if arm=='routing':
        params=dict(base.named_parameters())
        for n,value in before.items():
            change=params[n].detach()-value
            changes[n]=float(change.norm())
            if changes[n]<=0:raise ValueError('New parameter failed to learn: '+n)
            if n.endswith(('identities','priors')) and not (change.reshape(change.shape[0],-1).norm(dim=-1)>0).all():
                raise ValueError('Some group/head prior or identity rows did not learn')
    return base,model,opt,scaler,dict(passed=True,successful_updates=successes,attempts=len(history),
        skips=len(history)-successes,history=history,initial_scale=initial_scale,
        initial_lookahead=initial_lookahead,lookahead_crossed=True,changes=changes)

def boundaries(device,rank,world,*,amp=False):
    base,_,_,_=R.fresh('routing',device,world,trim=False);R.seed_everything(181);activate(base)
    base.eval();shapes=[1,2,3,17,65,97,128]
    with torch.no_grad(),model_precision(base,device,training=amp):
        for n in shapes:
            values,_=R.tensors(R.fixed_batch(2,n),device)
            if n>1:values[3][1,0,1:]=False
            if not base(*values).isfinite().all():raise ValueError('Nonfinite boundary shape')
        values,_=R.tensors(R.fixed_batch(3,7),device);expected=base(*values)
        perm=torch.tensor([4,1,6,0,3,2,5],device=device)
        close(base(*(v[:,:,perm] for v in values)),expected,amp=amp)
        close(base(*(v[:1] for v in values)),expected[:1],amp=amp)
    base.train();other=copy.deepcopy(base);other.mod.routing_checkpointed=False
    values,_=R.tensors(R.fixed_batch(2,65),device);rows=[]
    for target in (other,base):
        R.seed_everything(932+rank);target.zero_grad(set_to_none=True)
        with model_precision(target,device,training=amp):pred=target(*values);loss=pred.float().square().mean()
        loss.backward();rows.append((pred.detach(),{n:p.grad for n,p in target.named_parameters()}))
    close(rows[1][0],rows[0][0],amp=amp)
    for n,p in rows[1][1].items():close(p,rows[0][1][n],gradient=True,amp=amp)
    return dict(passed=True,amp=amp,shapes=shapes,checkpoint_particles=65,
        gradients=len(rows[1][1]),particle_permutation=True,event_isolation=True)

def source_trace(device,rank,world,*,amp=False):
    """Observe the real active native block endpoints independently of the bank."""
    base,_,_,_=R.fresh('routing',device,world,trim=False);R.seed_everything(819);activate(base);base.eval()
    entering={};leaving={};stored=[];consumed=[];handles=[]
    def pre(index):
        def hook(_m,args):entering[index]=(args[0],args[0].detach().clone())
        return hook
    def post(index):
        def hook(_m,_args,output):
            if not torch.equal(*entering[index]):raise ValueError('Native block mutated actual input')
            leaving[index]=output.detach().clone()
        return hook
    for i,b in enumerate(base.mod.blocks,1):
        handles.extend((b.register_forward_pre_hook(pre(i)),b.register_forward_hook(post(i))))
    handles.append(base.mod.depth_routing.source.register_forward_pre_hook(lambda _m,args:stored.append(args[0].detach().clone())))
    for i,c in enumerate(base.mod.depth_routing.consumers,3):
        handles.append(c.register_forward_pre_hook(lambda _m,args,i=i:consumed.append((i,(len(args)-3)//2))))
    try:
        values,_=R.tensors(R.fixed_batch(2,9),device);values[3][1,0,6:]=False;valid=values[3][:,0]
        with torch.no_grad(),model_precision(base,device,training=amp):base(*values)
        if len(stored)!=3 or consumed!=[(3,1),(4,1),(5,2),(6,2),(7,3),(8,3)]:
            raise ValueError('Real forward encoded future/partial/repeated sources')
        for g in range(3):
            expected=sum((leaving[l].transpose(0,1).float().masked_fill(~valid[...,None],0)
                -entering[l][1].transpose(0,1).float().masked_fill(~valid[...,None],0))
                for l in (2*g+1,2*g+2))
            torch.testing.assert_close(stored[g],expected,rtol=0,atol=0)
        boundary=(leaving[4].float()-leaving[2].float()).transpose(0,1).masked_fill(~valid[...,None],0)
        difference=float((boundary-stored[1]).abs().max())
        if difference<=0:raise ValueError('Active fixture did not distinguish cumulative shortcut copies')
    finally:
        for h in handles:h.remove()
    return dict(passed=True,amp=amp,groups=3,consumers=6,actual_endpoint_storage_unchanged=True,
        direct_copy_excluded=True,boundary_difference=difference,source_calls=3)

def rejection(arm,device,rank,world):
    for kind in ('empty_input','nonfinite'):
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
        if rank==0:
            if kind=='empty_input':values[-1][0]=False
            else:
                with torch.no_grad():next(base.parameters()).view(-1)[0]=float('inf')
        rejected=False
        try:R.step(base,model,opt,scaler,values,y,0,world)
        except (ValueError,FloatingPointError):rejected=True
        if not R.agree(rejected,device,world):raise ValueError('Failure not coherently rejected')
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    values,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
    # A deliberately rank-local overflow AFTER reduction tests the coordinator,
    # not just the fact ordinary DDP broadcasts an Inf through its gradient sum.
    settled=0
    for calibration in range(32):
        row=R.step(base,model,opt,scaler,values,y,calibration,world)
        settled=settled+1 if not row['skipped'] else 0
        if settled==2:break
    if settled!=2:raise ValueError('Controlled overflow probe did not settle')
    saved=copy.deepcopy(opt.state_dict());params=[p.detach().clone() for p in base.parameters()]
    opt.zero_grad(set_to_none=True)
    with model_precision(base,device,training=True):loss=F.cross_entropy(model(*values).float(),y)
    scaler.scale(loss).backward();scaler.unscale_(opt)
    if rank==0:next(p for p in base.parameters() if p.grad is not None).grad.view(-1)[0]=float('inf')
    skipped=R.optimizer_step(opt,scaler,list(base.parameters()),device,world)
    if skipped!=1:raise ValueError('Controlled overflow did not skip')
    compare(opt.state_dict(),saved,exact=True)
    for a,b in zip(base.parameters(),params):compare(a,b,exact=True)
    result=R.step(base,model,opt,scaler,values,y,2,world)
    if result['skipped']:raise ValueError('Finite update after controlled skip failed')
    rejected=False
    try:R.all_call(lambda:(_ for _ in ()).throw(OSError('fixture')) if rank==0 else None,world)
    except RuntimeError:rejected=True
    if not R.agree(rejected,device,world):raise ValueError('Rank-local I/O not propagated')
    old=R.STOP
    try:
        R.STOP=rank==0
        if not R.stopping(device,world):raise ValueError('Stop not coordinated')
    finally:R.STOP=old
    return dict(passed=True,empty_input=True,nonfinite=True,rank_local_io=True,stop=True,
        overflow=dict(tested=True,passed=True,successful_after=True,rank_local=True))
