"""Independent head math, unchanged-feature proofs and actual DDP learning gates."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from . import runtime as R,oracles
from .head import MultiModeHead,score,direction
from .model import build_model,head_key
from .config import PARITY,IDENTITY_POLICY
from .restart import compare
from part_ev_state_compare.model import state_branches
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision

def close(a,b,*,gradient=False,amp=False,ddp=False):
    if ddp:rtol=PARITY['ddp_gradient_rtol' if gradient else 'ddp_forward_rtol'];atol=PARITY['ddp_atol']
    else:
        prefix='amp_' if amp else '';kind='gradient' if gradient else 'forward'
        rtol=PARITY[prefix+kind+'_rtol'];atol=PARITY[prefix+kind+'_atol']
    torch.testing.assert_close(a,b,rtol=rtol,atol=atol)

def activate(base):
    with torch.no_grad():
        for state in state_branches(base):state.output.normal_(std=.02)

def dropout_off(base):
    for m in base.modules():
        if isinstance(m,nn.Dropout):m.p=0.
        if isinstance(getattr(m,'dropout',None),float):m.dropout=0.

def oracle(device):
    torch.manual_seed(908)
    head=MultiModeHead().to(device).double()
    z=torch.randn(2,128,device=device,dtype=torch.float64,requires_grad=True)
    actual=head(z);expected=oracles.logits(z,head.prototypes,head.class_bias,head.raw_scale)
    torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-10)
    params=(z,*head.parameters());probe=torch.randn_like(actual)
    ga=torch.autograd.grad(actual,params,probe,retain_graph=True)
    gb=torch.autograd.grad(expected,params,probe)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    p=head.prototypes.detach();bias=head.class_bias.detach();scale=head.raw_scale.detach()
    one=score(z,p[:,:1],bias,scale)
    torch.testing.assert_close(score(z,p[:,:1].expand_as(p),bias,scale),one,rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(score(z,p.repeat_interleave(2,1),bias,scale),actual,rtol=1e-9,atol=1e-10)
    u=direction(z)[0];v=direction(p)[0]
    scores=((1+63*scale.sigmoid())*torch.einsum('bd,ckd->bck',u,v)).detach().requires_grad_()
    logits=scores.logsumexp(-1)-__import__('math').log(4)+bias
    y=torch.tensor([1,8],device=device)
    grad=torch.autograd.grad(F.cross_entropy(logits,y,reduction='sum'),scores)[0]
    analytic=(logits.softmax(-1)-F.one_hot(y,10))[:,:,None]*scores.softmax(-1)
    torch.testing.assert_close(grad,analytic,rtol=1e-9,atol=1e-10)
    zero=torch.zeros(2,128,device=device,dtype=torch.float64,requires_grad=True)
    normalized=direction(zero)[0];normalized.sum().backward()
    if not zero.grad.isfinite().all():raise ValueError('Zero normalization backward failed')
    return dict(passed=True,precision='fp64',independent_loops=True,gradients=True,
        single_mode=True,duplicates=True,responsibility_gradients=True,finite_zero_backward=True)

def initial_identity(device,rank,world,*,amp=False):
    control,_,_,_=R.fresh('control',device,world,trim=True);initial=capture_rank_state(control)
    candidate,_,_,_=R.fresh('modes',device,world,trim=True)
    compare(capture_rank_state(candidate),initial,exact=True)
    originals={n:t for n,t in control.state_dict().items() if not head_key(n)}
    inventory=state_inventory(control,originals)
    if state_inventory(candidate,originals)!=inventory:raise ValueError('Shared identity inventory changed')
    shared=lambda base:{n:t for n,t in base.state_dict().items() if not head_key(n)}
    exact_state(shared(candidate),originals,inventory)
    R.seed_everything(190);activate(control)
    state=candidate.state_dict();state.update({n:t for n,t in control.state_dict().items() if not head_key(n)})
    candidate.load_state_dict(state)
    exact_state(shared(candidate),shared(control),inventory)
    modules={'trimmer':candidate.mod.trimmer,'embedding':candidate.mod.embed,'pairs':candidate.mod.pair_embed,
        'classifier':candidate.mod.fc,**{f'particle_{i}':b for i,b in enumerate(candidate.mod.blocks)},
        **{f'class_{i}':b for i,b in enumerate(candidate.mod.cls_blocks)}}
    counts={};handles=[];features={};records=[]
    def count(name):
        def callback(*_):counts[name]=counts.get(name,0)+1
        return callback
    for n,m in modules.items():handles.append(m.register_forward_hook(count(n)))
    # Compare H8, both class blocks and the exact fc input, not different logits.
    for which,base in enumerate((control,candidate)):
        for name,m in [('H8',base.mod.blocks[-1]),*[(f'class_{i}',b) for i,b in enumerate(base.mod.cls_blocks)]]:
            handles.append(m.register_forward_hook(lambda m,a,out,n=name,w=which:features.__setitem__((w,n),out)))
        handles.append(base.mod.fc.register_forward_pre_hook(lambda m,args,w=which:features.__setitem__((w,'z'),args[0])))
    values,_=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device)
    try:
        for which,base in enumerate((control,candidate)):
            base.train();base.mod.trimmer._counter=5;base.zero_grad(set_to_none=True);R.seed_everything(601+rank)
            with model_precision(base,device,training=amp):base(*values);loss=features[(which,'z')].float().square().mean()
            loss.backward()
            records.append(({n:p.grad.detach().clone() for n,p in base.named_parameters() if not head_key(n)},
                capture_rank_state(base),{n:t.detach().clone() for n,t in base.state_dict().items() if not head_key(n)}))
        for name in ('H8','class_0','class_1','z'):close(features[(0,name)],features[(1,name)],amp=amp)
        for n,p in records[0][0].items():close(p,records[1][0][n],gradient=True,amp=amp)
        compare(records[0][1],records[1][1],exact=True)
        state_evidence=post_forward_state(records[1][2],records[0][2],inventory,IDENTITY_POLICY)
        if counts!={n:1 for n in modules}:raise ValueError('Native pipeline count changed')
    finally:
        for h in handles:h.remove()
    return dict(passed=True,amp=amp,native_pipeline=counts,initial_state_exact=True,copied_state_exact=True,
        post_forward_state=state_evidence,rng_exact=True,
        nonzero_state=True,native_gradients=True,feature_points=['H8','class_0','class_1','z'],
        compares_logits=False,common_z_probe=True)

class OracleHead(MultiModeHead):
    def forward(self,z):
        with torch.autocast(z.device.type,enabled=False):
            return oracles.logits(z.float(),self.prototypes,self.class_bias,self.raw_scale)

def active_parity(arm,device,rank,world,*,amp=False):
    fast,_,_,_=R.fresh(arm,device,world,trim=False);R.seed_everything(84);activate(fast)
    slow=copy.deepcopy(fast)
    if arm=='modes':slow.mod.fc.__class__=OracleHead
    # Only StateMessage.training selects checkpointing; it has no dropout/BN.
    for state in state_branches(slow):state.eval()
    values,y=R.tensors(R.split_batch(R.fixed_batch(4,3),rank,world),device);rows=[]
    for base in (slow,fast):
        base.train()
        if base is slow:
            for state in state_branches(base):state.eval()
        base.zero_grad(set_to_none=True);R.seed_everything(75+rank)
        with model_precision(base,device,training=amp):pred=base(*values);loss=F.cross_entropy(pred.float(),y)
        loss.backward();rows.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
    close(rows[0][0],rows[1][0],amp=amp)
    for n,p in rows[1][1].items():
        if p is None or not torch.isfinite(p).all() or not p.count_nonzero():raise ValueError('Missing/zero active gradient: '+n)
        if n=='mod.fc.prototypes' and not (p.norm(dim=-1)>0).all():raise ValueError('A prototype lost its active gradient')
        close(p,rows[0][1][n],gradient=True,amp=amp)
    if fast._state_pair_cache.stem is not None or fast.mod.pair_embed._trimmed_mask is not None:raise ValueError('Leaked native cache')
    return dict(passed=True,amp=amp,gradients=len(rows[1][1]),checkpoint_backward=True,
        dense_active_reference=True,source_gradients=True)

def learning(arm,device,rank,world):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    before={n:p.detach().clone() for n,p in base.named_parameters() if head_key(n)}
    history=[];successes=0;initial_scale=scaler.get_scale();initial_lookahead=opt.step_counter
    for attempt in range(32):
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,7+attempt%3),rank,world),device)
        result=R.step(base,model,opt,scaler,values,y,attempt,world)
        history.append(dict(attempt=attempt+1,**{k:v for k,v in result.items() if k not in ('precision','mechanism')}))
        successes+=1-result['skipped']
        if successes==16:break
    if successes!=16:raise ValueError('Sixteen Ranger updates did not settle within 32 attempts')
    changes={n:float((p.detach()-before[n]).norm()) for n,p in base.named_parameters() if n in before}
    directions=[]
    if arm=='modes':
        if not all(v>0 for v in changes.values()):raise ValueError('Head parameter did not learn')
        delta=direction(base.mod.fc.prototypes.detach())[0]-direction(before['mod.fc.prototypes'])[0]
        directions=delta.norm(dim=-1).cpu().tolist()
        if not (delta.norm(dim=-1)>0).all():raise ValueError('Some prototype directions failed to move')
    return base,model,opt,scaler,dict(passed=True,successful_updates=successes,attempts=len(history),
        skips=len(history)-successes,history=history,initial_scale=initial_scale,
        initial_lookahead=initial_lookahead,lookahead_crossed=True,changes=changes,direction_changes=directions)

def boundaries(device,rank,world,*,amp=False):
    base,_,_,_=R.fresh('modes',device,world,trim=False);R.seed_everything(181);activate(base)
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
    base.train();other=copy.deepcopy(base);rows=[]
    for state in state_branches(other):state.eval()
    values,_=R.tensors(R.fixed_batch(2,65),device)
    for target in (other,base):
        R.seed_everything(932+rank);target.zero_grad(set_to_none=True)
        with model_precision(target,device,training=amp):pred=target(*values);loss=pred.float().square().mean()
        loss.backward();rows.append((pred.detach(),{n:p.grad for n,p in target.named_parameters()}))
    close(rows[0][0],rows[1][0],amp=amp)
    for n,p in rows[1][1].items():close(p,rows[0][1][n],gradient=True,amp=amp)
    return dict(passed=True,amp=amp,shapes=shapes,checkpoint_particles=65,
        gradients=len(rows[1][1]),particle_permutation=True,event_isolation=True)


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
    if arm=='modes':
        for bad in ('zero','nonfinite'):
            base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
            values,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
            if rank==0:
                with torch.no_grad():base.mod.fc.prototypes[0,0].fill_(0. if bad=='zero' else float('nan'))
            rejected=False
            try:R.step(base,model,opt,scaler,values,y,0,world)
            except FloatingPointError:rejected=True
            if not R.agree(rejected,device,world):raise ValueError('Degenerate head was not coherently rejected')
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
    return dict(passed=True,empty_input=True,nonfinite=True,rank_local_io=True,stop=True,degenerate_head=arm=='modes',
        overflow=dict(tested=True,passed=True,successful_after=True,rank_local=True))
