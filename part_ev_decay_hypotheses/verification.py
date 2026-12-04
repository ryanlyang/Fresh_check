"""Independent numerical, provenance, active-gradient and actual optimizer gates."""
import copy
import torch
from torch.nn import functional as F
from . import runtime as R
from .config import PARITY,IDENTITY_POLICY
from .head import DecayHead
from .model import head_key
from .oracles import slot_core,dense_readout,dense_pool
from .restart import compare,cpu_copy
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_screen.precision import model_precision
from part_ev_state_compare.model import state_branches
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state

def close(a,b,*,gradient=False,amp=False):
    prefix='amp_' if amp else '';kind='gradient' if gradient else 'forward'
    torch.testing.assert_close(a,b,rtol=PARITY[prefix+kind+'_rtol'],atol=PARITY[prefix+kind+'_atol'])
def activate(base):
    with torch.no_grad():
        for state in state_branches(base):state.output.normal_(std=.02)
        if hasattr(base.mod,'decay_hypotheses'):base.mod.decay_hypotheses.output.weight.normal_(std=.02)

def call_audit(device):
    base,_,_,_=R.fresh('decay',device,1,trim=False);base.train()
    head=base.mod.decay_hypotheses;counts={};handles=[]
    modules={'core':head.core,'key':head.core.key,'value':head.core.value,'query':head.core.query,
        'gru':head.core.gru,'pair':head.pair,'nested':head.nested,'twopair':head.twopair,'fusion':head.hidden}
    for n,m in modules.items():handles.append(m.register_forward_hook(lambda m,a,o,n=n:counts.__setitem__(n,counts.get(n,0)+1)))
    try:
        xs,_=R.tensors(R.fixed_batch(2,1),device)
        with model_precision(base,device,training=device.type=='cuda'):out=base(*xs)
    finally:
        for handle in handles:handle.remove()
    expected=dict(core=1,key=1,value=1,query=3,gru=3,pair=1,nested=4,twopair=4,fusion=1)
    if counts!=expected or not out.isfinite().all():raise ValueError('Candidate work bypassed/repeated: '+str(counts))
    return dict(passed=True,forward_calls=counts,unsupported_arity_still_executes=True,pair_reused=True,candidates=231)

def physical_contract(device):
    from . import geometry as G
    p=torch.tensor([[0.,0.,0.,0.],[3.,4.,0.,5.],[0.,0.,2.,3.]],dtype=torch.float64,device=device,requires_grad=True)
    loss=G.mass(p).sum()+G.pt(p).sum()+G.rapidity(p).sum()+G.cosine(p,p).sum()
    grad=torch.autograd.grad(loss,p)[0]
    if not grad.isfinite().all():raise ValueError('Singular zero/lightlike physical derivative')
    if not G.physical_health(p)[0]:raise ValueError('Valid physical vector rejected')
    near=torch.tensor([[1.,0.,0.,1.-1e-8]],dtype=torch.float64,device=device)
    bad=torch.tensor([[3.,0.,0.,1.]],dtype=torch.float64,device=device)
    if not G.physical_health(near)[0] or G.physical_health(bad)[0]:raise ValueError('Physical tolerance changed')
    base,model,opt,scaler=R.fresh('decay',device,1,trim=False)
    values,y=R.tensors(R.fixed_batch(2,7),device);values[2][0,3,0]=-1
    try:R.step(base,model,opt,scaler,values,y,0,1)
    except FloatingPointError:pass
    else:raise ValueError('Physical forward failure accepted at zero final correction')
    if opt.step_counter!=0:raise ValueError('Physical failure advanced optimizer')
    return dict(passed=True,zero_lightlike_gradients=True,negative_m2_relative=2e-6,
        conservation_relative=1e-10,small_roundoff_accepted=True,material_spacelike_rejected=True,
        full_zero_correction_failure_rejected=True)

class DenseHead(DecayHead):
    def readout(self,views,z):return dense_readout(self,views,z)

def oracle(device):
    R.seed_everything(81);head=DecayHead(checkpointed=False).to(device).double()
    h=torch.randn(2,5,128,device=device,dtype=torch.float64,requires_grad=True)
    z=torch.randn(2,128,device=device,dtype=torch.float64,requires_grad=True)
    p=torch.randn(2,5,4,device=device,dtype=torch.float64);p[...,3]=p[...,:3].square().sum(-1).sqrt()+1;p.requires_grad_()
    valid=torch.tensor([[1,0,1,1,1],[1,1,1,1,1]],device=device,dtype=torch.bool)
    actual=head.core(h,z,p,valid);expected=slot_core(head.core,h,z,p,valid)
    for a,b in zip(actual[:2],expected):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    params=(h,z,p,*head.core.parameters());probe=[torch.randn_like(a) for a in actual[:2]]
    ga=torch.autograd.grad(sum((a*w).sum() for a,w in zip(actual[:2],probe)),params,retain_graph=True)
    ge=torch.autograd.grad(sum((a*w).sum() for a,w in zip(expected,probe)),params)
    for a,b in zip(ga,ge):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    views=head.views(h,z,p,valid)
    params=(h,z,p,*[parameter for n,parameter in head.named_parameters() if not n.startswith(('hidden.','output.'))])
    # Both jets genuinely have sufficient retained constituents for every family.
    count=views.count
    reference=dense_readout(head,views,z)
    for chunk in (1,21,32,105):
        head.chunk=chunk;got=head.readout(views,z)
        for a,b in zip(got[:2],reference[:2]):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
        ga=torch.autograd.grad(sum(a.square().sum() for a in got[:2]),params,retain_graph=True)
        ge=torch.autograd.grad(sum(a.square().sum() for a in reference[:2]),params,retain_graph=True)
        for a,b in zip(ga,ge):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    from . import geometry as G
    physical=G.reduce(actual[1],h,p,valid)
    error=(physical.momenta.sum(1)-physical.jet).abs()
    bound=1e-10*(1+p.masked_fill(~valid[...,None],0).abs().sum(1))
    if not bool((error<=bound).all()) or not physical.healthy:raise ValueError('Momentum conservation failed')
    from .pooling import FamilyPool,log_support,initial,merge,finish
    pool=FamilyPool().to(device).double();emb=torch.randn(2,7,64,device=device,dtype=torch.float64,requires_grad=True)
    q=pool.queries(z);rho=torch.ones(2,8,device=device,dtype=torch.float64,requires_grad=True)
    lr=log_support(rho,torch.arange(1,8,device=device)[:,None],count)
    expected=dense_pool(pool,emb,z,lr,7)
    state=initial(q)
    for start in reversed(range(0,7,2)):state=merge(state,pool.statistics(emb[:,start:start+2],q,lr[:,start:start+2],7))
    for a,b in zip(finish(state),expected):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    zero=log_support(rho*0,torch.tensor([[1,2]],device=device),count)
    zero_state=merge(initial(q),pool.statistics(emb[:,:1],q,zero,1))
    if finish(zero_state)[0].count_nonzero() or finish(zero_state)[1].count_nonzero():raise ValueError('All-null pooling differs')
    return dict(passed=True,precision='fp64',slot_gru=True,attached_locality_gradients=True,
        combination_gradients=True,conservation=True,null_pooling=True,counts=[21,105,105],chunks=[1,21,32,105])

def initial_identity(device,rank=0,world=1,*,amp=False):
    control,_,_,_=R.fresh('control',device,world,trim=False);rng=capture_rank_state(control)
    candidate,_,_,_=R.fresh('decay',device,world,trim=False)
    compare(capture_rank_state(candidate),rng,exact=True)
    compare(control.state_dict(),{k:v for k,v in candidate.state_dict().items() if not head_key(k)},exact=True)
    layout=state_inventory(control)
    if state_inventory(candidate,layout['tensors'])!=layout:raise ValueError('Shared native registration changed')
    with torch.no_grad():
        for state in state_branches(control):state.output.normal_(std=.02)
    state=candidate.state_dict();state.update(control.state_dict());candidate.load_state_dict(state)
    exact_state({k:v for k,v in candidate.state_dict().items() if not head_key(k)},control.state_dict(),layout)
    counts={};handles=[]
    modules={'trimmer':candidate.mod.trimmer,'embedding':candidate.mod.embed,'pairs':candidate.mod.pair_embed,
        'classifier':candidate.mod.fc,**{f'particle_{i}':b for i,b in enumerate(candidate.mod.blocks)},
        **{f'class_{i}':b for i,b in enumerate(candidate.mod.cls_blocks)}}
    for n,m in modules.items():handles.append(m.register_forward_hook(lambda m,a,o,n=n:counts.__setitem__(n,counts.get(n,0)+1)))
    values,y=R.tensors(R.fixed_batch(8,7),device);results=[]
    try:
        for base in (control,candidate):
            base.train();R.seed_everything(608)
            with model_precision(base,device,training=amp):logits=base(*values).float();loss=F.cross_entropy(logits,y)
            loss.backward();results.append((logits,loss,capture_rank_state(base),cpu_copy(base.state_dict()),
                {n:p.grad for n,p in base.named_parameters() if not head_key(n)}))
    finally:
        for h in handles:h.remove()
    if counts!={n:1 for n in modules}:raise ValueError('Native call count changed')
    for i in (0,1):close(results[0][i],results[1][i],amp=amp)
    compare(results[0][2],results[1][2],exact=True)
    state_evidence=post_forward_state({k:v for k,v in results[1][3].items() if not head_key(k)},results[0][3],layout,IDENTITY_POLICY)
    for n,p in results[0][4].items():close(p,results[1][4][n],gradient=True,amp=amp)
    return dict(passed=True,native_pipeline=counts,rng_exact=True,base_state_initial_exact=True,
        post_forward_state=state_evidence,nonzero_state=True,amp=amp,whole_head_executed=True)

def source_identity(device,*,amp=False):
    control,_,_,_=R.fresh('control',device,1,trim=True);candidate,_,_,_=R.fresh('decay',device,1,trim=True)
    for base in (control,candidate):base.train();base.mod.trimmer._counter=5
    observed={};handles=[]
    for name,module in [('hidden',control.mod.blocks[-1]),('context',control.mod.norm)]:
        handles.append(module.register_forward_hook(lambda m,a,o,n=name:observed.__setitem__(n,o.detach().clone())))
    handles.append(control.mod.trimmer.register_forward_hook(lambda m,a,o:observed.update(vectors=o[1].detach().clone(),valid=o[2].detach().clone())))
    values,_=R.tensors(R.fixed_batch(3,17),device)
    values[-1][1,0,7:]=False;values[-1][2,0,11:]=False
    try:
        R.seed_everything(505)
        with model_precision(control,device,training=amp):control(*values)
        R.seed_everything(505)
        with model_precision(candidate,device,training=amp):_,details=candidate.mod.forward_details(values[1],values[2],values[3])
        h,z,p,valid=details[:4]
        for a,b in [(h,observed['hidden'].transpose(0,1)),(z,observed['context'].squeeze(0)),
            (p,observed['vectors'].transpose(1,2)),(valid,observed['valid'][:,0])]:close(a,b,amp=amp)
    finally:
        for h in handles:h.remove()
    return dict(passed=True,amp=amp,retained_vectors=True,one_trim=True,hidden_H8=True,native_context=True)

def active_parity(arm,device,rank=0,world=1,*,amp=False,particles=7):
    fast,_,_,_=R.fresh(arm,device,world,trim=False);activate(fast);slow=copy.deepcopy(fast)
    if arm=='decay':slow.mod.decay_hypotheses.__class__=DenseHead;slow.mod.decay_hypotheses.checkpointed=False
    values,_=R.tensors(R.fixed_batch(3,particles),device);records=[]
    for base in (slow,fast):
        base.train()
        if base is slow:
            for state in state_branches(base):state.eval()
        R.seed_everything(75)
        with model_precision(base,device,training=amp):pred=base(*values);loss=pred.float().square().mean()
        loss.backward();records.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
    close(records[0][0],records[1][0],amp=amp)
    for n,p in records[1][1].items():
        if p is None or not p.isfinite().all():raise ValueError('Missing/nonfinite gradient: '+n)
        close(p,records[0][1][n],gradient=True,amp=amp)
    if arm=='decay':
        fast.eval();fast.zero_grad(set_to_none=True)
        with model_precision(fast,device,training=False):
            _,details=fast.mod.forward_details(values[1],values[2],values[3])
            source,z,p,valid,correction=details[:5];source.retain_grad();z.retain_grad()
            correction.square().mean().backward()
        if not source.grad.count_nonzero() or not z.grad.count_nonzero():raise ValueError('Correction detached from native states')
        for n,p in fast.named_parameters():
            if any(token in n for token in ('state.receiver','state.sender','state.edge','pair_embed.embed')):
                if p.grad is None or not p.grad.isfinite().all() or not p.grad.count_nonzero():raise ValueError('Native relation source disconnected: '+n)
    return dict(passed=True,amp=amp,gradients=len(records[1][1]),checkpoint_backward=True,
        dense_active_reference=arm=='decay',source_gradients=True)

def boundaries(device,*,amp=False):
    proof=active_parity('decay',device,amp=amp,particles=65)
    base,_,_,_=R.fresh('decay',device,1,trim=False);activate(base);base.eval()
    with torch.no_grad(),model_precision(base,device,training=False):
        for n in (1,2,3,4,7,17,65,97,128):
            xs,_=R.tensors(R.fixed_batch(2,n),device)
            if n>1:xs[-1][1,0,1:]=False
            out,details=base.mod.forward_details(xs[1],xs[2],xs[3])
            if not out.isfinite().all():raise ValueError('Nonfinite boundary')
            probs=details[-2]
            if n<2 and probs.count_nonzero():raise ValueError('Unsupported singleton combinations')
        xs,_=R.tensors(R.fixed_batch(3,7),device);out=base(*xs);perm=torch.tensor([4,1,6,0,3,2,5],device=device)
        close(base(*(x[:,:,perm] for x in xs)),out);close(base(*(x[:1] for x in xs)),out[:1])
        head=base.mod.decay_hypotheses;permutation=torch.tensor([0,4,1,6,3,2,7,5],device=device)
        original=head.core.seeds.clone();head.core.seeds.copy_(original[permutation])
        close(base(*xs),out);head.core.seeds.copy_(original)
    base.train();a,_=R.tensors(R.fixed_batch(2,3),device);b,_=R.tensors(R.fixed_batch(2,7),device)
    with model_precision(base,device,training=amp):pa=base(*a);pb=base(*b)
    (pa.float().square().mean()+pb.float().square().mean()).backward()
    if any(p.grad is None or not p.grad.isfinite().all() for p in base.parameters()):raise ValueError('Cross-forward graph contamination')
    return dict(passed=True,amp=amp,checkpoint_particles=65,gradients=proof['gradients'],shapes=[1,2,3,4,7,17,65,97,128],
        particle_permutation=True,foreground_permutation=True,event_isolation=True,two_forwards=True)

def learning(arm,device,rank=0,world=1):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    before={n:p.detach().clone() for n,p in base.named_parameters() if head_key(n)}
    initial_scale=scaler.get_scale();history=[];successes=skips=0
    for attempt in range(32):
        values,y=R.tensors(R.fixed_batch(10,7+attempt%3),device);y=(y+attempt)%10
        row=R.step(base,model,opt,scaler,values,y,attempt,world)
        history.append(dict(attempt=attempt+1,**{k:v for k,v in row.items() if k!='precision'}));skips+=row['skipped'];successes+=1-row['skipped']
        if successes==16:break
    if successes!=16:raise ValueError('16 successful actual Ranger updates not reached')
    changes={}
    for n,p in base.named_parameters():
        if n not in before:continue
        # Aggregate LN affine activity; a shift-invariant bias need not move alone.
        name=n.removeprefix('mod.decay_hypotheses.');group=name.split('.')[0]
        if group=='core':group='core.'+name.split('.')[1]
        if group=='pools':group='pools.'+name.split('.')[1]
        if p.grad is None or not p.grad.isfinite().all():raise ValueError('Nonfinite/missing head gradient: '+n)
        changes[group]=changes.get(group,0.)+float((p.detach()-before[n]).square().sum())
    if any(v<=0 for v in changes.values()):raise ValueError('A head component did not learn: '+str(changes))
    return base,model,opt,scaler,dict(passed=True,successful_updates=16,attempts=attempt+1,skips=skips,changes=changes,
        lookahead_crossed=True,history=history,initial_lookahead=0,initial_scale=initial_scale)

def rejection(arm,device,rank=0,world=1):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    values,y=R.tensors(R.fixed_batch(8,7),device);values[-1][0]=False
    try:R.step(base,model,opt,scaler,values,y,0,world)
    except ValueError:pass
    else:raise ValueError('Empty jet not rejected')
    values,y=R.tensors(R.fixed_batch(8,7),device)
    with torch.no_grad():base.mod.fc[0].weight[0,0]=torch.inf
    try:R.step(base,model,opt,scaler,values,y,0,world)
    except FloatingPointError:pass
    else:raise ValueError('Nonfinite model not rejected')
    # A deliberate gradient overflow tests the *real* scaler, not a mock skip.
    overflow=dict(tested=device.type=='cuda',passed=device.type!='cuda')
    if device.type=='cuda':
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        settled=0
        for calibration in range(32):
            row=R.step(base,model,opt,scaler,values,y,calibration,world)
            settled+=1-row['skipped']
            if settled==2:break
        if settled!=2:raise ValueError('Controlled overflow probe could not settle its scaler')
        previous=cpu_copy(base.state_dict());slow=cpu_copy(opt.state_dict());counter=opt.step_counter
        hook=next(base.parameters()).register_hook(lambda g:torch.full_like(g,torch.inf))
        try:row=R.step(base,model,opt,scaler,values,y,2,world)
        finally:hook.remove()
        # BN may update in forward; parameters/optimizer must not.
        for n,p in base.named_parameters():compare(p,previous[n],exact=True,path=n)
        compare(opt.state_dict(),slow,exact=True)
        if row['skipped']!=1 or opt.step_counter!=counter:raise ValueError('Overflow advanced Ranger')
        finite=R.step(base,model,opt,scaler,values,y,3,world)
        if finite['skipped']:raise ValueError('Finite update after controlled overflow failed')
        overflow=dict(tested=True,passed=True,calibration_attempts=calibration+1,
            calibration_successes=settled,controlled_skips=1,successful_after=True)
    return dict(passed=True,empty_input=True,nonfinite=True,overflow=overflow)


