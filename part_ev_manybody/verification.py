"""Disposable math, active native/model, tile and learning admission proofs."""
from copy import deepcopy
import math
import types
import torch
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PARITY,IDENTITY_POLICY
from .moments import distinct_moments,normalize_positive,order_views
from .model import build_model,head_key
from .oracle import enumerate_moments,oracle_head
from . import runtime as R

def compare_tensor(actual,expected,rtol,atol):
    torch.testing.assert_close(actual,expected,rtol=rtol,atol=atol)
    error=(actual.detach().double()-expected.detach().double()).abs()
    if not bool(error.isfinite().all()):raise ValueError('Nonfinite comparison')
    return float((error/(atol+rtol*expected.detach().double().abs())).max()) if error.numel() else 0.

def math_checks(device,*,small=False):
    seed_everything(771);cases=[];worst=0.;double_worst=0.;normalized_worst=0.
    ns=(1,4) if small else (1,2,3,4,6)
    kinds=('random',) if small else ('random','constant','zero','tiny','saturated')
    for n in ns:
        for kind in kinds:
            if R.stopped():raise TimeoutError('Math admission stopped before complete coverage')
            roles=[torch.randn(2,2,n,3,device=device).tanh() for _ in range(3)]
            if kind=='constant':roles=[torch.full_like(v,.8) for v in roles]
            if kind=='zero':roles=[torch.zeros_like(v) for v in roles]
            if kind=='tiny':roles=[v*1e-4 for v in roles]
            mask=torch.ones(2,2,n,device=device,dtype=torch.bool)
            mask[1,0,1::2]=False;mask[1,1]=False
            scores=torch.randn(2,2,2,n,device=device)*(100 if kind=='saturated' else 1)
            pi=normalize_positive(1+.5*scores.tanh(),mask)
            fit=distinct_moments(*roles,pi,mask)
            expected=enumerate_moments(*(v.double() for v in roles),pi.double(),mask)
            double_fit=distinct_moments(*(v.double() for v in roles),pi.double(),mask)
            for key in expected:
                lhs=fit[key] if isinstance(fit[key],list) else [fit[key]]
                rhs=expected[key] if isinstance(expected[key],list) else [expected[key]]
                doubles=double_fit[key] if isinstance(double_fit[key],list) else [double_fit[key]]
                for actual,target,dp in zip(lhs,rhs,doubles):
                    worst=max(worst,compare_tensor(actual.double(),target,1e-4,1e-5))
                    double_worst=max(double_worst,compare_tensor(dp,target,1e-9,1e-10))
            for q in range(3):
                views=order_views(fit['means'][q],fit['rho'][q],family_count=(3,3,1)[q],block='fixture')
                reference=order_views(expected['means'][q],expected['rho'][q],family_count=(3,3,1)[q],block='fixture')
                for a,b in zip(views,reference):normalized_worst=max(normalized_worst,compare_tensor(a.double(),b,3e-4,1e-4))
            if not bool(fit['flags'].all()):raise ValueError('Bounded distinct moments failed health')
            cases.append(dict(n=n,kind=kind))
    # Independent gradients include weights, Z and rho/RMS, not just products.
    abc=[torch.randn(1,1,4,3,device=device,dtype=torch.float64).tanh().requires_grad_() for _ in range(3)]
    score=torch.randn(1,2,1,4,device=device,dtype=torch.float64,requires_grad=True)
    mask=torch.ones(1,1,4,device=device,dtype=torch.bool);mask[0,0,1]=False
    def efficient(*args):
        *roles,s=args;weights=normalize_positive(1+.5*s.tanh(),mask)
        fit=distinct_moments(*roles,weights,mask)
        return torch.cat([torch.cat(order_views(v,r,family_count=f,block='fixture'),-1)
            for v,r,f in zip(fit['means'],fit['rho'],(3,3,1))],-1)
    if not torch.autograd.gradcheck(efficient,(*abc,score),fast_mode=True):raise ValueError('Moment gradcheck failed')
    pi=normalize_positive(1+.5*score.tanh(),mask)
    expected=enumerate_moments(*abc,pi,mask)
    actual=efficient(*abc,score)
    reference=torch.cat([torch.cat(order_views(v,r,family_count=f,block='fixture'),-1)
        for v,r,f in zip(expected['means'],expected['rho'],(3,3,1))],-1)
    cotangent=torch.randn_like(actual)
    left=torch.autograd.grad((actual*cotangent).sum(),(*abc,score),retain_graph=True)
    right=torch.autograd.grad((reference*cotangent).sum(),(*abc,score),retain_graph=True)
    grad_ratio=max(compare_tensor(a,b,1e-7,1e-9) for a,b in zip(left,right))
    if any(not bool(g.isfinite().all()) for g in left):raise ValueError('Nonfinite math gradients')
    semantic=semantic_checks(device)
    return dict(passed=True,cases=cases,independent_ordered_enumeration=True,gradcheck=True,semantic=semantic,
        body_orders=[2,3,4],receiver_exclusion=True,unsupported_exact_zero=True,
        maximum_raw_tolerance_ratio=worst,maximum_double_tolerance_ratio=double_worst,
        maximum_normalized_tolerance_ratio=normalized_worst,maximum_gradient_tolerance_ratio=grad_ratio)

def semantic_checks(device):
    """Executable signed-order, support, self-mask and gradient witnesses."""
    from .messages import ManyBodyHead
    a=torch.tensor([[[[1.],[-1.]]]],device=device,dtype=torch.float64)
    mask=torch.ones(1,1,2,device=device,dtype=torch.bool);pi=torch.full((1,1,1,2),.5,device=device,dtype=torch.float64)
    left=distinct_moments(a,a,a,pi,mask);right=distinct_moments(a,-a,a,pi,mask)
    if left['means'][1][0,0,0,0]!=-1 or right['means'][1][0,0,0,0]!=1:
        raise ValueError('Signed distinct products became products of means/clamps')
    inputs=[v.clone().requires_grad_() for v in (a,a,a)];weight=pi.clone().requires_grad_()
    third=distinct_moments(*inputs,weight,mask)
    grads=torch.autograd.grad(third['means'][2].sum()+third['rho'][2].sum(),(*inputs,weight))
    if any(not bool(g.eq(0).all()) for g in grads):raise ValueError('Unsupported-order gradients nonzero')
    one=torch.ones(1,1,3,1,device=device,dtype=torch.float64)
    result=distinct_moments(one,one,one,torch.full((1,1,1,3),1/3,device=device,dtype=torch.float64),
        torch.ones(1,1,3,device=device,dtype=torch.bool))
    compare_tensor(result['means'][2],torch.ones_like(result['means'][2]),1e-9,1e-10)
    compare_tensor(result['masses'][2],torch.full_like(result['masses'][2],6/27),1e-9,1e-10)
    # Actual architecture and parameter/score gradients, not only generalized R=3 fixtures.
    seed_everything(83);head=ManyBodyHead().to(device).double()
    with torch.no_grad():
        for p in (head.readout2,head.readout3,head.readout4):p.normal_(std=.02)
        head.score.weight.normal_(std=.05);head.score.bias.normal_(std=.02)
    oracle=deepcopy(head)
    x=torch.randn(1,2,4,32,device=device,dtype=torch.float64,requires_grad=True)
    y=x.detach().clone().requires_grad_();eligible=torch.ones(1,2,4,device=device,dtype=torch.bool)
    eligible[0,0,0]=False;eligible[0,1,1]=False
    out,flags=head(x,eligible);expected,_=oracle_head(oracle,y,eligible)
    compare_tensor(out,expected,1e-9,1e-10);cotangent=torch.randn_like(out)
    (out*cotangent).sum().backward();(expected*cotangent).sum().backward()
    compare_tensor(x.grad,y.grad,1e-7,1e-9)
    for p,q in zip(head.parameters(),oracle.parameters()):
        if p.grad is None or not bool(p.grad.abs().max()>0):raise ValueError('Head gradient coverage incomplete')
        compare_tensor(p.grad,q.grad,1e-7,1e-9)
    if not bool(x.grad[~eligible].eq(0).all()) or not bool(flags.all()):raise ValueError('Excluded-source gradient leaked')
    junk=x.detach().clone();junk[~eligible]=float('nan')
    clean,_=head(junk,eligible);compare_tensor(clean,out,1e-9,1e-10)
    junk[eligible]=float('inf');_,invalid=head(junk,eligible)
    if bool(invalid.all()):raise ValueError('Valid source overflow hidden by tanh')
    raw=1+.5*torch.randn_like(pi).tanh()
    compare_tensor(normalize_positive(raw,mask),normalize_positive(raw*9,mask),1e-9,1e-10)
    return dict(signed_distinct_not_product_of_means=True,ordered_factorial=True,
        unsupported_gradients_zero=True,masked_source_gradient_zero=True,padding_nan_ignored=True,
        valid_source_overflow_rejected=True,actual_head_gradient_oracle=True,weight_scale_invariance=True)

def activate_native(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)

def activate(model):
    activate_native(model)
    with torch.no_grad():
        for state in state_branches(model):
            if not hasattr(state,'many_body'):continue
            head=state.many_body
            for p in (head.readout2,head.readout3,head.readout4):p.normal_(std=.02)
            # Break uniform-weight score-bias gauge in this disposable active
            # gradient fixture only. Production score initialization stays zero.
            head.score.weight.normal_(std=.05);head.score.bias.normal_(std=.02)

def identity(device,*,amp=False):
    seed_everything(101);control=build_model('control',trim=False).to(device)
    seed_everything(101);candidate=build_model(trim=False).to(device)
    layout=state_inventory(control)
    common=lambda model:{k:v for k,v in model.state_dict().items() if not head_key(k)}
    exact_state(common(candidate),common(control),layout)
    activate_native(control)
    candidate.load_state_dict(dict(candidate.state_dict(),**control.state_dict()))
    seed_everything(101);tile16=build_model('control',trim=False,control_tile=16).to(device)
    tile16.load_state_dict(control.state_dict())
    values,y=R.tensors(R.fixed_batch(10,17),device);outputs=[];states=[];rng=[];grads=[]
    for model in (control,tile16,candidate):
        seed_everything(991);model.train();model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            output=model(*values);torch.nn.functional.cross_entropy(output.float(),y).backward()
        outputs.append(output.detach());states.append(deepcopy(common(model)));rng.append(capture_rank_state(model))
        grads.append({n:p.grad.detach().clone() for n,p in model.named_parameters() if not head_key(n) and p.grad is not None})
    from .restart import compare
    comparisons=[]
    vr,va=(2e-3,2e-3) if amp else (1e-5,1e-6)
    gr,ga=(1e-2,1e-3) if amp else (1e-4,1e-5)
    for i,label in ((1,'native_tile16'),(2,'candidate_zero')):
        ratio=compare_tensor(outputs[i],outputs[0],vr,va)
        if grads[i].keys()!=grads[0].keys():raise ValueError('Native gradient inventory changed')
        grad=max(compare_tensor(grads[i][k],grads[0][k],gr,ga) for k in grads[0])
        compare(rng[i],rng[0],exact=True)
        comparisons.append(dict(label=label,output_ratio=ratio,gradient_ratio=grad,
            post_forward_state=post_forward_state(states[i],states[0],layout,IDENTITY_POLICY)))
    return dict(passed=True,amp=amp,initial_exact=True,native_rng_exact=True,native_state_active=True,
        shared_gradient_tensors=len(grads[0]),comparisons=comparisons)

def active_parity(device,*,amp=False):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    seed_everything(101);slow=build_model(trim=False,checkpointed=False,tile=64).to(device)
    slow.load_state_dict(fast.state_dict())
    for state in state_branches(slow):
        if hasattr(state,'many_body'):state.many_body.forward=types.MethodType(oracle_head,state.many_body)
    values,y=R.tensors(R.fixed_batch(2,4),device);outputs=[];gradients=[]
    for model in (slow,fast):
        seed_everything(883);model.train()
        with model_precision(model,device,training=amp):
            output=model(*values);torch.nn.functional.cross_entropy(output.float(),y).backward()
        outputs.append(output.detach());gradients.append({n:p.grad for n,p in model.named_parameters()})
    vr,va=(2e-3,2e-3) if amp else (3e-4,1e-4)
    gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
    output_ratio=compare_tensor(outputs[1],outputs[0],vr,va);ratio=0.;heads=[];native=[];bias=[]
    for name,actual in gradients[1].items():
        expected=gradients[0][name]
        if actual is None or expected is None or not bool(actual.isfinite().all()):raise ValueError('Missing gradient: '+name)
        ratio=max(ratio,compare_tensor(actual,expected,gr,ga))
        if head_key(name):
            if not bool(actual.abs().max()>0):raise ValueError('Dead active head: '+name)
            heads.append(name)
        elif '.state.' in name and bool(actual.abs().max()>0):native.append(name)
        if '.pair_embed.reference.embed.heads.' in name and bool(actual.abs().max()>0):bias.append(name)
    if len(heads)!=14 or len(native)!=32 or not bias:raise ValueError('Native/new active gradient coverage incomplete')
    return dict(passed=True,amp=amp,independent_ordered_enumeration=True,active_parameters=heads,
        native_state_parameters=native,layerwise_bias_parameters=bias,gradient_tensors=len(gradients[1]),
        maximum_gradient_tolerance_ratio=ratio,maximum_output_tolerance_ratio=output_ratio)

def tile_equivalence(device,*,amp=False):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    seed_everything(101);slow=build_model(trim=False,checkpointed=False,tile=64).to(device);slow.load_state_dict(fast.state_dict())
    ratios=[]
    for n in (17,65,97):
        values,y=R.tensors(R.fixed_batch(2,n),device);values[3][1,0,1::2]=False
        rows=[];grads=[]
        for model in (slow,fast):
            seed_everything(992);model.train();model.zero_grad(set_to_none=True)
            with model_precision(model,device,training=amp):
                out=model(*values);torch.nn.functional.cross_entropy(out.float(),y).backward()
            rows.append(out.detach());grads.append({k:p.grad for k,p in model.named_parameters()})
        vr,va=(2e-3,2e-3) if amp else (3e-4,1e-4)
        gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
        ratio=compare_tensor(rows[1],rows[0],vr,va)
        gradient=max(compare_tensor(grads[1][k],grads[0][k],gr,ga) for k in grads[0])
        ratios.append(dict(particles=n,output_ratio=ratio,gradient_ratio=gradient))
    return dict(passed=True,amp=amp,production_tile=16,oracle_tile=64,checkpoint_vs_uncheckpointed=True,cases=ratios)

def learning(device):
    model,opt,scaler=R.fresh('manybody',device,trim=False)
    before={n:p.detach().clone() for n,p in model.named_parameters() if head_key(n)}
    maxima={n:0. for n in before};history=[];successes=0
    while successes<16:
        if len(history)>=64 or R.stopped():raise ValueError('Learning did not settle')
        values,y=R.tensors(R.fixed_batch(10,7+len(history)%3),device)
        result=R.step(model,opt,scaler,values,y,len(history),amp=device.type=='cuda')
        history.append({k:v for k,v in result.items() if k not in ('precision','diagnostics')})
        successes+=1-result['skipped']
        for name,p in model.named_parameters():
            if name in maxima and p.grad is not None and bool(p.grad.isfinite().all()):maxima[name]=max(maxima[name],float(p.grad.abs().max()))
    records=[]
    for name,p in model.named_parameters():
        if name not in before:continue
        update=float((p.detach()-before[name]).abs().max())
        if maxima[name]<=0 or ('.readout' in name and update<=0):raise ValueError('Dead learning tensor: '+name)
        records.append(dict(name=name,gradient_max=maxima[name],maximum_update=update))
    return model,opt,scaler,dict(passed=True,attempts=len(history),successful_updates=16,parameters=records,history=history)

def overflow_probe(model,opt,scaler,device):
    from part_ev_screen.data import batch_fingerprint
    if device.type!='cuda':scaler=torch.amp.GradScaler('cpu',enabled=True)
    counter=opt.step_counter;before=[p.detach().clone() for p in model.parameters()]
    parameter=model.mod.blocks[6].attn.attention.state.many_body.readout2
    handle=parameter.register_hook(lambda g:torch.full_like(g,float('inf')))
    raw=R.fixed_batch(10,7);values,y=R.tensors(raw,device)
    try:first=R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda')
    finally:handle.remove()
    if first['skipped']!=1 or opt.step_counter!=counter or any(not torch.equal(a,b) for a,b in zip(before,model.parameters())):
        raise ValueError('Overflow advanced optimizer/Lookahead')
    next_raw=R.fixed_batch(10,8);values,y=R.tensors(next_raw,device)
    second=R.step(model,opt,scaler,values,y,1,amp=device.type=='cuda')
    if second['skipped'] or opt.step_counter!=(counter+1)%6:raise ValueError('Finite next update failed')
    return dict(passed=True,cuda_amp=device.type=='cuda',skipped=1,optimizer_unchanged_on_skip=True,
        next_successful=True,attempts=2,consumed_batches=2,different_inputs=batch_fingerprint(raw)!=batch_fingerprint(next_raw))

def boundaries(device,*,amp=False):
    seed_everything(101);model=build_model(trim=False).to(device).eval();activate(model)
    multiplicities=[1,2,3,4,16,17,63,64,65,97,128]
    for n in multiplicities:
        values,_=R.tensors(R.fixed_batch(2,n),device)
        if n>2:values[3][1,0,1::2]=False
        model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            a=model(*values);b=model(*values);(a.float().square().mean()+b.float().square().mean()).backward()
        if not bool(a.isfinite().all()) or any(p.grad is None or not bool(p.grad.isfinite().all()) for p in model.parameters()):
            raise ValueError('Multiplicity/backward health failed')
        if model._state_pair_cache.stem is not None:raise ValueError('Pair cache survived')
    values,_=R.tensors(R.fixed_batch(3,17),device);order=torch.randperm(17,device=device)
    with torch.no_grad(),model_precision(model,device,training=amp):
        expected=model(*values);permuted=model(*(v[:,:,order] for v in values));single=model(*(v[:1] for v in values))
    vr,va=(2e-3,2e-3) if amp else (3e-4,1e-4)
    compare_tensor(permuted,expected,vr,va);compare_tensor(single,expected[:1],vr,va)
    calls={};handles=[];tiles={}
    modules={'trimmer':model.mod.trimmer,'embed':model.mod.embed,'pairs':model.mod.pair_embed,'fc':model.mod.fc}
    modules.update({f'block{i}':b for i,b in enumerate(model.mod.blocks)})
    modules.update({f'class{i}':b for i,b in enumerate(model.mod.cls_blocks)})
    modules.update({f'mha{i}':b.attn.attention.reference for i,b in enumerate(model.mod.blocks)})
    for name,module in modules.items():
        def count(_m,_a,_v,name=name):calls[name]=calls.get(name,0)+1
        handles.append(module.register_forward_hook(count))
    for i,state in enumerate(state_branches(model)):
        method='normalized_chunk' if i<6 else 'fused_tile';fn=getattr(state,method)
        def counted(self,*args,index=i,original=fn):tiles[str(index)]=tiles.get(str(index),0)+1;return original(*args)
        setattr(state,method,types.MethodType(counted,state))
    valid=values[3][:,0].bool();offsets={6:0,7:0}
    for i in (6,7):
        def check_eligibility(_module,args,index=i):
            eligible=args[1];start=offsets[index];stop=start+eligible.shape[1]
            expected=valid[:,start:stop,None]&valid[:,None,:]
            expected=expected&(torch.arange(start,stop,device=device)[:,None]!=torch.arange(17,device=device)[None,:])[None]
            if not torch.equal(eligible,expected):raise ValueError('Global receiver exclusion/offset changed')
            offsets[index]=stop
        handles.append(state_branches(model)[i].many_body.register_forward_pre_hook(check_eligibility))
    try:
        with torch.no_grad(),model_precision(model,device,training=amp):model(*values)
    finally:
        for handle in handles:handle.remove()
    if (calls!={k:1 for k in modules} or tiles!={str(i):1 if i<6 else 2 for i in range(8)}
            or offsets!={6:17,7:17}):
        raise ValueError('Native call/tile schedule changed')
    measured_tiles=dict(tiles)  # Later exception injection must not rewrite this witness.
    def fail(*_):raise ValueError('injected head exception')
    handle=state_branches(model)[7].many_body.register_forward_pre_hook(fail)
    try:
        try:model(*values)
        except ValueError as exc:
            if str(exc)!='injected head exception':raise
        else:raise ValueError('Exception not injected')
    finally:handle.remove()
    if model._state_pair_cache.stem is not None or any(b.attn._bias is not None for b in model.mod.blocks):
        raise ValueError('Cache/bias survived exception')
    return dict(passed=True,amp=amp,multiplicities=multiplicities,two_forwards=True,checkpoint_backward=True,
        permutation=True,batch_isolation_eval=True,exception_cleanup=True,global_eligibility_verified=True,
        native_calls=calls,tile_calls_at_17=measured_tiles)

def failures(device):
    model,opt,scaler=R.fresh('manybody',device,trim=False)
    with torch.no_grad():state_branches(model)[6].many_body.score.bias.fill_(float('inf'))
    values,y=R.tensors(R.fixed_batch(4,7),device)
    before=[p.detach().clone() for p in model.parameters()]
    try:R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda')
    except FloatingPointError:pass
    else:raise ValueError('Pre-tanh overflow hidden by zero readouts')
    if opt.step_counter or any(not torch.equal(a,b) for a,b in zip(before,model.parameters())):
        raise ValueError('Invalid forward reached optimizer')
    factors=torch.ones(1,1,3,2,device=device);mask=torch.ones(1,1,3,device=device,dtype=torch.bool)
    invalid=torch.tensor([[[[1.,-1.,1.]]]],device=device)
    fit=distinct_moments(factors,factors,factors,invalid,mask)
    if bool(fit['flags'].all()):raise ValueError('Invalid supported probability/mass accepted')
    return dict(passed=True,pre_tanh_overflow_rejected=True,invalid_supported_mass_rejected=True,
        zero_readouts_no_bypass=True,rejected_before_backward=True,optimizer_not_advanced=True)
