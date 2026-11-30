"""Independent math, native arithmetic, active gradients and actual Ranger gates."""
import copy
from contextlib import nullcontext
import torch
from torch.nn import functional as F
from . import runtime as R
from .config import PARITY
from .model import head_key
from .normalization import transport,coordinate
from .oracles import positive
from .observations import NATIVE,DENSE
from .restart import compare,cpu_copy
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_screen.precision import model_precision
from part_ev_state_compare.model import state_branches

def close(a,b,*,gradient=False,amp=False):
    prefix='amp_' if amp else '';kind='gradient' if gradient else 'forward'
    torch.testing.assert_close(a,b,rtol=PARITY[prefix+kind+'_rtol'],atol=PARITY[prefix+kind+'_atol'])

def activate(base):
    with torch.no_grad():
        for state in state_branches(base):state.output.normal_(std=.02)

def primitive(device,*,amp=False):
    """Actual deployed MHA parity plus fixed-dropout proof for all value paths."""
    from unittest.mock import patch
    from . import native_attention as A
    from .normalization import coordinate
    from .budget import SenderBudget
    base,_,_,_=R.fresh('transport',device,1,trim=False);activate(base)
    attention=base.mod.blocks[4].attn.attention;attention.transport_checkpointed=False
    mha=attention.reference;mha.train()
    with torch.no_grad():mha.out_proj.bias.uniform_(-.03,.03)
    q=torch.randn(7,2,128,device=device,requires_grad=True)
    valid=torch.tensor([[1,1,0,1,0,1,1],[1,0,1,0,0,0,0]],device=device,dtype=torch.bool)
    bias=torch.randn(16,7,7,device=device,requires_grad=True)
    stem=torch.randn(2,64,7,7,device=device,requires_grad=True);attention.bind(stem,valid)
    with model_precision(base,device,training=amp):
        R.seed_everything(488);native,p_native=mha(q,q,q,key_padding_mask=~valid,
            attn_mask=bias,need_weights=True,average_attn_weights=False)
        native_rng=capture_rank_state(base)
        R.seed_everything(488);scores,p0,v=A.project(mha,q,q,q,~valid,bias,valid)
        w=A.dropout(p0,mha);out=A.ordinary(w,v,mha)
        close(out,native,amp=amp);close(w,p_native,amp=amp)
        compare(capture_rank_state(base),native_rng,exact=True)
        variables=(q,bias,mha.in_proj_weight,mha.in_proj_bias,mha.out_proj.weight,mha.out_proj.bias)
        a=torch.autograd.grad(out.float().square().mean(),variables,retain_graph=True)
        b=torch.autograd.grad(native.float().square().mean(),variables,retain_graph=True)
        for x,y in zip(a,b):close(x,y,gradient=True,amp=amp)
        # Deterministic mask, not two accidentally equal random dropout calls.
        lc,_=attention.transport(q,valid)
        mixed,_,_=coordinate(scores,p0,lc,attention.transport.gate,valid,checkpointed=False)
        mask=(torch.arange(mixed.numel(),device=device).reshape_as(mixed)%3!=0).to(mixed.dtype)
        known=mixed*mask/(1-mha.dropout)
        expected=A.ordinary(known,v,mha)
        ev=torch.einsum('hod,bhid->bhio',attention.edge_projection,
            torch.einsum('bhij,bdij->bhid',known,stem))
        delta=attention.state(known,stem,q,valid)
        expected=expected+F.linear((ev+delta).permute(2,0,1,3).reshape_as(q),
            mha.out_proj.weight,bias=None)*valid.T[...,None]
        seen={};real_einsum=torch.einsum;real_ordinary=A.ordinary
        def ordinary(w,v,m):seen['ordinary']=w;return real_ordinary(w,v,m)
        def einsum(eq,*xs):
            if eq=='bhij,bdij->bhid':seen['ev']=xs[0]
            return real_einsum(eq,*xs)
        handle=attention.state.register_forward_pre_hook(lambda m,args:seen.__setitem__('state',args[0]))
        def fixed_drop(flat,p=0.,**kw):
            if flat.shape!=(16,7,7) or p!=mha.dropout:raise ValueError('Dropout layout changed')
            return flat*mask.view_as(flat)/(1-p)
        try:
            with patch.object(F,'dropout',side_effect=fixed_drop) as drop,patch.object(A,'ordinary',side_effect=ordinary),\
                    patch.object(torch,'einsum',side_effect=einsum),\
                    patch.object(F,'_in_projection_packed',wraps=F._in_projection_packed) as packed,\
                    patch.object(torch,'baddbmm',wraps=torch.baddbmm) as score:
                actual,_=attention(q,q,q,key_padding_mask=~valid,attn_mask=bias,average_attn_weights=False)
            close(actual,expected,amp=amp)
            if drop.call_count!=1 or packed.call_count!=1 or score.call_count!=1:raise ValueError('Repeated native projection/score/dropout')
            if seen['ordinary'] is not seen['ev'] or seen['ev'] is not seen['state']:raise ValueError('Value paths do not share W')
        finally:handle.remove();attention.clear();attention.state.cache.clear()
    return dict(passed=True,amp=amp,native_dtype=str(p0.dtype),mixed_dtype=str(mixed.dtype),
        packed_projections=1,score_evaluations=1,dropouts=1,shared_weight_object=True,
        out_bias_once=True,native_gradients=True,rng_exact=True,nonzero_state=True)

def oracle(device):
    R.seed_everything(81);dtype=torch.float64
    from .budget import SenderBudget
    from .oracles import budget_formula
    budget=SenderBudget().to(device).double()
    valid=torch.tensor([[1,0,1,1],[1,0,0,0]],dtype=torch.bool,device=device)
    query=torch.randn(4,2,128,dtype=dtype,device=device,requires_grad=True)
    actual,healthy=budget(query,valid);expected=budget_formula(budget,query,valid)
    torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-10)
    probe=torch.randn_like(actual);params=(query,*budget.input.parameters(),budget.output.weight)
    ag=torch.autograd.grad((actual*probe).sum(),params,retain_graph=True)
    bg=torch.autograd.grad((expected*probe).sum(),params)
    for a,b in zip(ag,bg):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    for n in (1,2,3,7):
        valid=torch.ones(2,n,dtype=torch.bool,device=device)
        if n>1:valid[1,1::2]=False
        s=torch.randn(2,8,n,n,dtype=dtype,device=device,requires_grad=True)
        z=torch.randn(2,8,n,dtype=dtype,device=device,requires_grad=True)
        count=valid.sum(-1).to(dtype)[:,None,None]
        c=.05+.95*count*z.masked_fill(~valid[:,None],-torch.inf).softmax(-1)
        lc=c.log().masked_fill(~valid[:,None],0)
        g=torch.randn(8,dtype=dtype,device=device,requires_grad=True)
        p0=s.masked_fill(~valid[:,None,None],-torch.inf).softmax(-1)
        expected=positive(s,lc,valid)
        for chunk in (1,2,8):
            mixed,t,health=coordinate(s,p0,lc,g,valid,chunk=chunk,checkpointed=True)
            torch.testing.assert_close(t,expected,rtol=1e-9,atol=1e-10)
            ref=p0+g.sigmoid()[None,:,None,None]*(expected-p0)
            ref=torch.where(valid[:,None,:,None],ref,p0)
            torch.testing.assert_close(mixed,ref,rtol=1e-9,atol=1e-10)
            probe=torch.randn_like(mixed)
            a=torch.autograd.grad((mixed*probe).sum(),(s,z,g),retain_graph=True)
            b=torch.autograd.grad((ref*probe).sum(),(s,z,g),retain_graph=True)
            for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
            if not health or not all(x.isfinite().all() for x in a):raise ValueError('Unsafe padded backward')
    # Fixed capacities isolate cross-row coordination from global budget context.
    s=torch.tensor([[[[1.,-.2,.4],[.3,1.,-.4],[-.1,.5,.8]]]],dtype=dtype,device=device,requires_grad=True)
    valid=torch.ones(1,3,dtype=torch.bool,device=device);lc=torch.zeros(1,1,3,dtype=dtype,device=device)
    t,_=transport(s,lc,valid);grad=torch.autograd.grad(t[0,0,1,0],s)[0][0,0,0,0]
    delta=1e-5;plus=s.detach().clone();minus=plus.clone();plus[0,0,0,0]+=delta;minus[0,0,0,0]-=delta
    finite=(transport(plus,lc,valid)[0][0,0,1,0]-transport(minus,lc,valid)[0][0,0,1,0])/(2*delta)
    torch.testing.assert_close(grad,finite,rtol=1e-7,atol=1e-9)
    if grad.abs()<1e-7:raise ValueError('Missing cross-row coordination')
    return dict(passed=True,precision='fp64',independent_positive=True,gradients=True,
        budget_formula=True,budget_gradients=True,sizes=[1,2,3,7],head_groups=[1,2,8],
        cross_row_jacobian=float(grad),finite_difference=float(finite))

def initial_identity(device,rank=0,world=1,*,amp=False):
    control,_,_,_=R.fresh('control',device,world,trim=False)
    initial=capture_rank_state(control)
    candidate,_,_,_=R.fresh('transport',device,world,trim=False)
    compare(capture_rank_state(candidate),initial,exact=True)
    compare(control.state_dict(),{n:p for n,p in candidate.state_dict().items() if not head_key(n)},exact=True)
    activate(control);state=candidate.state_dict();state.update(control.state_dict());candidate.load_state_dict(state)
    values,y=R.tensors(R.fixed_batch(8,9),device);records=[]
    counts={};handles=[];block_outputs=[{},{}]
    modules={'trimmer':candidate.mod.trimmer,'embedding':candidate.mod.embed,'pairs':candidate.mod.pair_embed,
        'classifier':candidate.mod.fc,**{f'particle_{i}':b for i,b in enumerate(candidate.mod.blocks)},
        **{f'class_{i}':b for i,b in enumerate(candidate.mod.cls_blocks)}}
    for n,m in modules.items():handles.append(m.register_forward_hook(
        lambda _m,_a,_o,n=n:counts.__setitem__(n,counts.get(n,0)+1)))
    for which,base in enumerate((control,candidate)):
        for index,block in enumerate(base.mod.blocks):
            handles.append(block.register_forward_hook(lambda m,a,out,i=index,w=which:
                block_outputs[w].__setitem__(i,out.detach().clone())))
    try:
        for base in (control,candidate):
            base.train();R.seed_everything(608);token=NATIVE.set(base is candidate)
            try:
                with model_precision(base,device,training=amp):logits=base(*values);loss=F.cross_entropy(logits,y)
                loss.backward()
            finally:NATIVE.reset(token)
            records.append((logits,loss,capture_rank_state(base),cpu_copy(base.state_dict()),
                {n:p.grad for n,p in base.named_parameters() if not head_key(n)}))
    finally:
        for h in handles:h.remove()
    if counts!={n:1 for n in modules}:raise ValueError('Native pipeline executed more than once')
    for index in (0,1):close(records[0][index],records[1][index],amp=amp)
    compare(records[0][2],records[1][2],exact=True)
    for i in range(8):close(block_outputs[0][i],block_outputs[1][i],amp=amp)
    for n,p in records[0][4].items():close(p,records[1][4][n],gradient=True,amp=amp)
    compare(records[0][3],{k:v for k,v in records[1][3].items() if not head_key(k)},exact=True)
    return dict(passed=True,native_pipeline=counts,rng_exact=True,base_state_exact=True,
        backbone_gradients=len(records[0][4]),nonzero_state=True,amp=amp,forced_native_only=True,
        block_outputs=list(range(8)))

def active_parity(arm,device,rank=0,world=1,*,amp=False,particles=11):
    fast,_,_,_=R.fresh(arm,device,world,trim=False);activate(fast)
    slow=copy.deepcopy(fast)
    for b in slow.mod.blocks:
        attn=b.attn.attention
        if hasattr(attn,'transport'):attn.transport_checkpointed=False
    values,_=R.tensors(R.fixed_batch(3,particles),device);records=[]
    for base in (slow,fast):
        base.train()
        if base is slow:
            # StateMessage has no dropout/BN: its training flag only selects
            # pure chunk checkpointing. Compare the complete uncheckpointed
            # graph without altering native block/dropout/BN train behavior.
            for state in state_branches(base):state.eval()
        R.seed_everything(75);token=DENSE.set(base is slow and arm=='transport')
        try:
            with model_precision(base,device,training=amp):pred=base(*values);loss=pred.float().square().mean()
            loss.backward()
        finally:DENSE.reset(token)
        records.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
    close(records[1][0],records[0][0],amp=amp)
    for n,p in records[1][1].items():
        if p is None or not torch.isfinite(p).all():raise ValueError('Missing/nonfinite gradient: '+n)
        close(p,records[0][1][n],gradient=True,amp=amp)
    if fast._state_pair_cache.stem is not None:raise ValueError('Pair cache leaked')
    return dict(passed=True,gradients=len(records[1][1]),amp=amp,checkpoint_backward=True,
        dense_active_reference=arm=='transport',source_gradients=True)

def boundaries(device,*,amp=False):
    proof=active_parity('transport',device,amp=amp,particles=65)
    base,_,_,_=R.fresh('transport',device,1,trim=False);activate(base);base.eval()
    with torch.no_grad(),model_precision(base,device,training=False):
        for n in (1,2,3,17,65,97,128):
            xs,_=R.tensors(R.fixed_batch(2,n),device)
            if n>1:xs[-1][1,0,1:]=False
            if not base(*xs).isfinite().all():raise ValueError('Nonfinite shape boundary')
        xs,_=R.tensors(R.fixed_batch(3,7),device);out=base(*xs)
        perm=torch.tensor([4,1,6,0,3,2,5],device=device)
        close(base(*(x[:,:,perm] for x in xs)),out)
        close(base(*(x[:1] for x in xs)),out[:1])
    # Two forwards before backward must retain their own explicit graph inputs.
    base.train();a,_=R.tensors(R.fixed_batch(2,5),device);b,_=R.tensors(R.fixed_batch(2,7),device)
    with model_precision(base,device,training=amp):x=base(*a);y=base(*b)
    (x.float().square().mean()+y.float().square().mean()).backward()
    if any(p.grad is None or not p.grad.isfinite().all() for p in base.parameters()):raise ValueError('Cross-forward graph contamination')
    return dict(passed=True,amp=amp,checkpoint_particles=65,gradients=proof['gradients'],
        shapes=[1,2,3,17,65,97,128],particle_permutation=True,event_isolation=True,two_forwards=True)

def learning(arm,device,rank=0,world=1):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    before={n:p.detach().clone() for n,p in base.named_parameters() if head_key(n)}
    initial_scale=scaler.get_scale();successes=skips=0;history=[]
    for attempt in range(32):
        values,y=R.tensors(R.fixed_batch(10,7+attempt%5),device);y=(y+attempt)%10
        row=R.step(base,model,opt,scaler,values,y,attempt,world)
        history.append(dict(attempt=attempt+1,**{k:v for k,v in row.items() if k!='precision'}))
        skips+=row['skipped'];successes+=1-row['skipped']
        if successes==16:break
    if successes!=16:raise ValueError('Sixteen successful updates not reached within32')
    changes={}
    for n,p in base.named_parameters():
        if n not in before:continue
        change=(p.detach()-before[n]).norm()
        if not change.isfinite() or change==0 or p.grad is None or not p.grad.isfinite().all():
            raise ValueError('New component not learning: '+n)
        changes[n]=float(change)
    return base,model,opt,scaler,dict(passed=True,successful_updates=16,attempts=attempt+1,
        skips=skips,changes=changes,lookahead_crossed=True,history=history,
        initial_lookahead=0,initial_scale=initial_scale)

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

