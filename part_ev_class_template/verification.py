"""Disposable numerical and active full-model admission, never accuracy claims."""
from copy import deepcopy
import types
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PARITY,IDENTITY_POLICY
from .matching import match,independent_reference,summarize,direction
from .oracle import primal_scaling,converged,constrained_primal,explicit_summaries
from .model import build_model,head_key
from . import runtime as R


def math_checks(device,*,small=False):
    seed_everything(771);cases=[];worst=0.;ratio=0.;convergence_error=0.
    for n in ((1,3) if small else (1,2,3,7,17,128)):
        for kind in (('random',) if small else ('random','identical','zero','opposite')):
            x=direction(torch.randn(2,n,32,device=device,dtype=torch.float64))
            atoms=direction(torch.randn(3,8,32,device=device,dtype=torch.float64))
            if kind=='identical':x=x[:,:1].expand_as(x).clone()
            if kind=='zero':x.zero_()
            if kind=='opposite':
                x.zero_();x[:,:,0]=1;x[:,1::2,0]=-1
                atoms.zero_();atoms[:,:,0]=1;atoms[:,1::2,0]=-1
            valid=torch.ones(2,n,device=device,dtype=torch.bool)
            if n>2:valid[1,1::2]=False
            raw=torch.where(valid,2*torch.randn(2,n,device=device,dtype=x.dtype).tanh(),-torch.inf)
            a=torch.where(valid,.5/valid.sum(-1,keepdim=True).to(x.dtype)+.5*raw.softmax(-1),0.)
            proportions=.5/8+.5*(2*torch.randn(3,8,device=device,dtype=x.dtype).tanh()).softmax(-1)
            delta=torch.tensor([.10001,.39999],device=device,dtype=x.dtype)
            b=torch.cat((delta[:,None,None].expand(-1,3,1),(1-delta[:,None,None])*proportions[None]),-1)
            c=torch.cat((torch.ones(2,3,n,1,device=device,dtype=x.dtype),1-torch.einsum('bnd,ckd->bcnk',x,atoms)),-1)
            c=torch.where(valid[:,None,:,None],c,0.)
            fast=match(c,a,b,valid,checkpointed=False)
            slow=primal_scaling(c,a,b,valid)
            torch.testing.assert_close(fast.plan,slow.plan,rtol=1e-8,atol=1e-10)
            if not bool(fast.healthy.all()):raise ValueError('Finite transport marginal health failed')
            fp32=match(c.float(),a.float(),b.float(),valid,checkpointed=False)
            err=(fp32.plan.double()-fast.plan).abs()
            ratio=max(ratio,float((err/(2e-5+2e-4*fast.plan.abs())).max()))
            worst=max(worst,float(err.max()))
            if ratio>1:raise ValueError('FP32 transport precision bound')
            ref=independent_reference(c,a,b,valid)
            ff,ss,healthy=summarize(x,atoms,a,b,proportions,delta,valid,c,fast,ref)
            ef,es=explicit_summaries(x,atoms,a,b,proportions,delta,valid,c,slow,ref)
            torch.testing.assert_close(ff,ef,rtol=1e-8,atol=1e-10)
            torch.testing.assert_close(ss,es,rtol=1e-8,atol=1e-10)
            log_ratio=torch.where(valid[:,None,:,None],fast.log_plan-ref.log_plan,0.)
            torch.testing.assert_close(ss[...,2],.25*(fast.plan*log_ratio).sum((-1,-2)),rtol=2e-4,atol=2e-5)
            if not bool(healthy.all()):raise ValueError('Summary health failed')
            for jet in range(2):
                ids=valid[jet]
                for cls in range(3):
                    p,j,_=converged(c[jet,cls,ids].cpu().numpy(),a[jet,ids].cpu().numpy(),b[jet,cls].cpu().numpy())
                    error=np.abs(fast.plan[jet,cls,ids].cpu().numpy()-p)
                    convergence_error=max(convergence_error,float(error.max()))
                    if error.max()>5e-4 or error.sum()>2e-3:raise ValueError('Finite versus converged plan bound')
                    # JP = JQ + gap, all computed from identical masses/costs.
                    if abs(float(ss[jet,cls,1]+ss[jet,cls,2])-j)>2e-3:
                        raise ValueError('Finite objective versus converged primal bound')
            cases.append(dict(n=n,kind=kind))
    c=(torch.rand(1,2,3,3,device=device,dtype=torch.float64)*2).requires_grad_()
    al=torch.randn(1,3,device=device,dtype=torch.float64,requires_grad=True)
    bl=torch.randn(1,2,3,device=device,dtype=torch.float64,requires_grad=True)
    valid=torch.ones(1,3,device=device,dtype=torch.bool)
    def run(cost,sl,tl,*,oracle=False):
        a=.5/3+.5*sl.softmax(-1);b=.5/3+.5*tl.softmax(-1)
        return (primal_scaling if oracle else match)(cost,a,b,valid,checkpointed=False).plan
    probe=torch.randn_like(c)
    left=torch.autograd.grad((run(c,al,bl)*probe).sum(),(c,al,bl))
    right=torch.autograd.grad((run(c,al,bl,oracle=True)*probe).sum(),(c,al,bl))
    gradient_worst=0.
    for actual,target in zip(left,right):
        torch.testing.assert_close(actual,target,rtol=1e-7,atol=1e-9)
        gradient_worst=max(gradient_worst,float((actual-target).abs().max()))
    if not torch.autograd.gradcheck(run,(c,al,bl),eps=1e-6,atol=1e-9,rtol=1e-7,fast_mode=True):
        raise ValueError('Finite-program gradcheck failed')
    primal_cases=[]
    for cost in (np.array([[.2,1.3],[1.7,.4]]),np.array([[.1,.3,.8],[.7,.2,.9],[.8,.7,.1]])):
        a=np.arange(1,len(cost)+1,dtype=np.float64);a/=a.sum()
        b=np.arange(cost.shape[1],0,-1,dtype=np.float64);b/=b.sum()
        p,j=constrained_primal(cost,a,b);q,k,_=converged(cost,a,b)
        if np.max(np.abs(p-q))>2e-6 or abs(j-k)>1e-9:raise ValueError('Independent constrained primal disagreement')
        primal_cases.append(list(cost.shape))
    # Independent retrieval double-counts a persuasive source; coupled budget cannot.
    cost=torch.tensor([[[[0.,0.],[2.,2.]]]],device=device,dtype=torch.float64)
    a=torch.tensor([[.5,.5]],device=device,dtype=cost.dtype)
    b=torch.tensor([[[.5,.5]]],device=device,dtype=cost.dtype);v=torch.ones(1,2,device=device,dtype=torch.bool)
    p=match(cost,a,b,v,checkpointed=False);q=independent_reference(cost,a,b,v)
    if float(q.plan.sum(-1)[0,0,0])<.99 or float(p.row_error.max())>1e-12:raise ValueError('Collision fixture did not enforce budget')
    collision_gap=.25*(p.plan*(p.log_plan-q.log_plan)).sum()
    if float(collision_gap)<.1:raise ValueError('Missing competition information')
    constant=match(torch.ones_like(cost),a,b,v,checkpointed=False)
    torch.testing.assert_close(constant.plan,a[:,None,:,None]*b[:,:,None,:],rtol=1e-8,atol=1e-10)
    return dict(passed=True,cases=cases,gradcheck=True,independent_primal_scaling=True,
        constrained_primal_shapes=primal_cases,explicit_summaries=True,kl_gap_identity=True,
        collision_budget=True,constant_cost=True,maximum_fit_error=worst,
        maximum_fit_tolerance_ratio=ratio,maximum_convergence_error=convergence_error,
        maximum_gradient_error=gradient_worst)


def activate(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)
        if hasattr(model.mod,'class_template'):
            head=model.mod.class_template
            head.output.weight.normal_(std=.02)
            for module in (head.source_score,head.background_score,head.delta_score):
                module.weight.normal_(std=.1);module.bias.normal_(std=.1)
            head.target_logits.normal_(std=.1)


def active_parity(device,*,amp=False,particles=7):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    slow=build_model(trim=False,checkpointed=False).to(device);slow.load_state_dict(fast.state_dict())
    def oracle_forward(self,h,z,valid):
        correction,flags,_=self.forward_details(h,z,valid,solver=primal_scaling)
        return correction,flags
    slow.mod.class_template.forward=types.MethodType(oracle_forward,slow.mod.class_template)
    values,y=R.tensors(R.fixed_batch(4,particles),device)
    if particles>2:values[3][1,0,1::2]=False
    outputs=[];gradients=[]
    for model in (slow,fast):
        model.train();seed_everything(883)
        with model_precision(model,device,training=amp):
            pred=model(*values);F.cross_entropy(pred.float(),y).backward()
        outputs.append(pred.detach());gradients.append({n:p.grad for n,p in model.named_parameters()})
    vr,va=(2e-3,2e-3) if amp else (2e-4,2e-5)
    gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
    torch.testing.assert_close(outputs[1],outputs[0],rtol=vr,atol=va)
    worst=0.;ratio=0.;active=[];native_active=[]
    if gradients[0].keys()!=gradients[1].keys():raise ValueError('Active parameter inventory changed')
    for name,actual in gradients[1].items():
        expected=gradients[0][name]
        if actual is None or expected is None or not bool(actual.isfinite().all()):raise ValueError('Missing/nonfinite gradient: '+name)
        torch.testing.assert_close(actual,expected,rtol=gr,atol=ga)
        worst=max(worst,float((actual-expected).abs().max()))
        ratio=max(ratio,float(((actual-expected).abs()/(ga+gr*expected.abs())).max()))
        if '.state.' in name and bool(actual.abs().max()>0):native_active.append(name)
        if head_key(name):
            if not bool(actual.abs().max()>0):raise ValueError('Inactive active-probe head parameter: '+name)
            active.append(name)
    if len(active)!=23 or len(native_active)!=32:raise ValueError('Incomplete native/new gradient coverage')
    return dict(passed=True,amp=amp,particles=particles,independent_primal_scaling=True,
        active_parameters=active,native_state_parameters=native_active,
        gradient_tensors=len(gradients[1]),maximum_gradient_error=worst,maximum_gradient_tolerance_ratio=ratio)


def failures(device):
    seed_everything(21)
    valid=torch.ones(1,3,device=device,dtype=torch.bool)
    bad=match(torch.ones(1,1,3,2,device=device),torch.full((1,3),1/6,device=device),
        torch.full((1,1,2),.5,device=device),valid,checkpointed=False)
    if bool(bad.healthy.all()):raise ValueError('Invalid mass accepted')
    model,opt,scaler=R.fresh('template',device,trim=False)
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    values,truth=R.tensors(R.fixed_batch(4,7),device)
    with torch.no_grad():model.mod.class_template.atoms[0,0].zero_()
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    try:R.step(model,opt,scaler,values,truth,0,amp=device.type=='cuda')
    except FloatingPointError:pass
    else:raise ValueError('Invalid template hidden by native logits')
    if opt.step_counter!=0 or any(not torch.equal(before[n],p) for n,p in model.named_parameters()):
        raise ValueError('Invalid matching forward reached optimizer')
    model,opt,scaler=R.fresh('template',device,trim=False)
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    from . import matching as matching_module
    original_segment=matching_module._segment
    def broken_segment(*args):
        u,v=original_segment(*args)
        return u+.1,v
    with patch.object(matching_module,'_segment',broken_segment):
        try:R.step(model,opt,scaler,values,truth,0,amp=device.type=='cuda')
        except FloatingPointError:pass
        else:raise ValueError('Broken marginal hidden by native logits')
    if (opt.step_counter!=0 or any(p.grad is not None or not torch.equal(before[n],p)
            for n,p in model.named_parameters()) or model._state_pair_cache.stem is not None):
        raise ValueError('Broken marginal reached backward/optimizer or leaked native cache')
    amp_schedule=False
    if device.type=='cuda':
        model,opt,scaler=R.fresh('template',device,trim=False)
        before={n:p.detach().clone() for n,p in model.named_parameters()}
        scale=scaler.get_scale()
        handle=model.mod.class_template.output.weight.register_hook(lambda g:torch.full_like(g,float('inf')))
        try:result=R.step(model,opt,scaler,values,truth,0,amp=True)
        finally:handle.remove()
        if (result['skipped']!=1 or opt.step_counter!=0 or scaler.get_scale()!=scale/2
                or any(not torch.equal(before[n],p) for n,p in model.named_parameters())):
            raise ValueError('Intentional AMP overflow advanced optimizer or lost skip accounting')
        amp_schedule=True
    return dict(passed=True,invalid_mass=True,invalid_atom=True,invalid_marginal_full_model=True,
        amp_skip_schedule=amp_schedule,
        solver_failure_rejected_before_backward=True,optimizer_not_advanced=True)

def identity(device,*,amp=False):
    seed_everything(101);native=build_model('control',trim=False).to(device)
    seed_everything(101);candidate=build_model(trim=False).to(device)
    layout=state_inventory(native)
    common=lambda model:{k:v for k,v in model.state_dict().items() if not head_key(k)}
    exact_state(common(candidate),common(native),layout)
    values,y=R.tensors(R.fixed_batch(10,7),device);outputs=[];states=[];rng=[];grads=[]
    for model in (native,candidate):
        seed_everything(991);model.train();model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            pred=model(*values);F.cross_entropy(pred.float(),y).backward()
        outputs.append(pred.detach());states.append(deepcopy(common(model)))
        rng.append(capture_rank_state(model))
        grads.append({n:p.grad.detach().clone() for n,p in model.named_parameters()
                      if p.grad is not None and not head_key(n)})
    torch.testing.assert_close(outputs[1].float(),outputs[0].float(),rtol=PARITY['forward_rtol'],atol=PARITY['forward_atol'])
    if grads[0].keys()!=grads[1].keys():raise ValueError('Native gradient inventory changed')
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name],grads[0][name],rtol=PARITY['gradient_rtol'],atol=PARITY['gradient_atol'])
    from .restart import compare
    compare(rng[1],rng[0],exact=True)
    state=post_forward_state(states[1],states[0],layout,IDENTITY_POLICY)
    return dict(passed=True,initial_exact=True,post_forward_state=state,native_rng_exact=True,
                shared_gradient_tensors=len(grads[0]),amp=amp)


def learning(device):
    model,opt,scaler=R.fresh('template',device,trim=False)
    before={n:p.detach().clone() for n,p in model.named_parameters() if head_key(n)}
    successes=0;attempts=0;gradient_max={n:0. for n in before};history=[]
    while successes<16:
        if attempts>=64 or R.stopped():raise ValueError('Learning probe failed to settle')
        raw=R.fixed_batch(10,7+attempts%3);values,y=R.tensors(raw,device)
        values[3][1,0,1::2]=False
        result=R.step(model,opt,scaler,values,y,attempts,amp=device.type=='cuda')
        attempts+=1;successes+=1-result['skipped']
        for n,p in model.named_parameters():
            if n in gradient_max and p.grad is not None and bool(p.grad.isfinite().all()):
                gradient_max[n]=max(gradient_max[n],float(p.grad.abs().max()))
        history.append({k:v for k,v in result.items() if k not in ('precision','diagnostics')})
    evidence=[]
    for n,p in model.named_parameters():
        if n not in before:continue
        change=float((p.detach()-before[n]).abs().max())
        if (not n.endswith('.bias') and gradient_max[n]<=0) or (n.endswith('output.weight') and change<=0):
            raise ValueError('Learning probe dead parameter: '+n)
        evidence.append(dict(name=n,gradient_max=gradient_max[n],maximum_update=change))
    return model,opt,scaler,dict(passed=True,successful_updates=16,attempts=attempts,
                               parameters=evidence,history=history)


def boundaries(device,*,amp=False):
    seed_everything(101);model=build_model(trim=False).to(device).eval();activate(model)
    tested=[]
    for n in (1,2,16,17,65,97,128):
        values,_=R.tensors(R.fixed_batch(2,n),device)
        if n>2:values[3][1,0,1::2]=False
        model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            a=model(*values);b=model(*values);(a.float().square().mean()+b.float().square().mean()).backward()
        if not bool(a.isfinite().all()) or any(p.grad is None or not bool(p.grad.isfinite().all()) for p in model.parameters()):
            raise ValueError('Boundary forward/backward failed')
        if model._state_pair_cache.stem is not None:raise ValueError('State cache survived forward')
        tested.append(n)
    values,_=R.tensors(R.fixed_batch(3,7),device);order=torch.tensor([4,1,6,0,3,2,5],device=device)
    with torch.no_grad(),model_precision(model,device,training=amp):
        expected=model(*values);permuted=model(*(v[:,:,order] for v in values));single=model(*(v[:1] for v in values))
    rtol,atol=(2e-3,2e-3) if amp else (2e-4,2e-5)
    torch.testing.assert_close(permuted,expected,rtol=rtol,atol=atol)
    torch.testing.assert_close(single,expected[:1],rtol=rtol,atol=atol)
    calls={};handles=[]
    modules={'trimmer':model.mod.trimmer,'embed':model.mod.embed,'pairs':model.mod.pair_embed,'fc':model.mod.fc}
    modules.update({f'block{i}':b for i,b in enumerate(model.mod.blocks)})
    modules.update({f'class{i}':b for i,b in enumerate(model.mod.cls_blocks)})
    modules.update({f'mha{i}':b.attn.attention.reference for i,b in enumerate(model.mod.blocks)})
    try:
        for name,module in modules.items():
            def count(_m,_a,_v,name=name):calls[name]=calls.get(name,0)+1
            handles.append(module.register_forward_hook(count))
        with torch.no_grad(),model_precision(model,device,training=amp):model(*values)
    finally:
        for handle in handles:handle.remove()
    if calls!={n:1 for n in modules}:raise ValueError('Native call order/count changed')
    def fail(*_):raise ValueError('injected stage failure')
    handle=model.mod.class_template.register_forward_pre_hook(fail)
    try:
        try:model(*values)
        except ValueError as exc:
            if str(exc)!='injected stage failure':raise
        else:raise ValueError('Exception fixture not exercised')
    finally:handle.remove()
    if model._state_pair_cache.stem is not None:raise ValueError('Cache survived exception')
    return dict(passed=True,amp=amp,multiplicities=tested,two_forwards=True,checkpoint_backward=True,
        permutation=True,batch_isolation_eval=True,exception_cleanup=True,native_calls=calls)
