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
from .geometry import measurements,physical,position,residual,asinc,positive_c2
from .fitting import fit,tangent,deleted,support,solve,bounded_step
from .oracle import helix_root,finite_fit,explicit_tangent,nonlinear_fit
from .model import build_model,head_key
from . import runtime as R


def math_checks(device,*,small=False):
    seed_everything(771);cases=[];worst=0.
    for n in ((1,2,3,7) if small else (1,2,3,7,17,128)):
        for kind in ('ordinary','parallel','saturated','missing','neutral','masked'):
            values,_=R.tensors(R.fixed_batch(1,n),device);f,p=values[1],values[2]
            if kind=='parallel':
                p[:,0]=2;p[:,1]=0;p[:,2]=1;f[:,5]=1
            if kind=='saturated':f[:,11]=1;f[:,13]=-1
            if kind=='missing':f[:,12]=0;f[:,14]=1
            if kind=='neutral':f[:,5]=0
            if kind=='masked' and n>1:values[3][...,1:]=False
            m=measurements(f,p,values[3][:,0].bool())
            logits=torch.randn(1,n,6,device=device,dtype=torch.float64,requires_grad=True)*.1
            w,a=fit(logits,m);t=tangent(w,a[...,:4].transpose(1,2),m)
            gate=support(w,a,m,t)[-1];rr=deleted(w,a[...,:4].transpose(1,2),m,t,checkpointed=False)
            loss=w.square().sum()+a.square().sum()+rr.square().mean()+gate.sum()
            gradient=torch.autograd.grad(loss,logits)[0]
            if not bool(torch.isfinite(gradient).all()):raise ValueError('Nonfinite conditional boundary gradient')
            if kind in ('missing','neutral') and bool(gate.any()):raise ValueError('No-evidence support gate not zero')
            cases.append(dict(n=n,kind=kind,finite_gradient=True))
    # Independent scalar helix roots, both signs, zero-field limit.
    u=np.array([.6,.8,0.]);normal=np.array([.8,-.6,0.])
    for k in (-.005,0.,.005):
        v=torch.tensor([[[.23,-.16,.31]]],device=device,dtype=torch.float64)
        value,_=physical(v,torch.tensor(u,device=device),torch.tensor(normal,device=device),
                         v.new_tensor(.7),v.new_tensor(k))
        reference=helix_root(v[0,0].cpu().numpy(),u,normal,.7,k)
        error=float(np.max(np.abs(value.detach().cpu().numpy()[0,0]-reference)))
        worst=max(worst,error)
        if error>1e-9:raise ValueError('Independent helix root disagreement')
    values,_=R.tensors(R.fixed_batch(1,4),device);m=measurements(values[1],values[2],values[3][:,0].bool())
    # Direct observation/domain Jacobians, not only an end-to-end fit comparison.
    probe=torch.tensor([[[.004,-.006,.008]]],device=device,dtype=torch.float64,requires_grad=True)
    observed,jac=residual(probe,m)
    automatic=torch.autograd.functional.jacobian(lambda value:residual(value,m)[0],probe)
    torch.testing.assert_close(jac[0,0],automatic[0,0,:,:,0,0],atol=1e-10,rtol=1e-8)
    if not torch.autograd.gradcheck(lambda value:residual(value,m)[0],(probe,),eps=1e-6,atol=1e-7,rtol=1e-5):
        raise ValueError('Observation-map gradient check failed')
    logits=torch.randn(1,4,6,device=device,dtype=torch.float64,requires_grad=True)*.1
    w,a=fit(logits,m);slow_w,slow_a=finite_fit(logits,m)
    torch.testing.assert_close(w,slow_w,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(a,slow_a,atol=1e-9,rtol=1e-8)
    grad=torch.autograd.grad(w.square().sum()+a.square().sum(),logits,retain_graph=True)[0]
    slow_grad=torch.autograd.grad(slow_w.square().sum()+slow_a.square().sum(),logits)[0]
    torch.testing.assert_close(grad,slow_grad,atol=1e-8,rtol=1e-6)
    max_gradient=float((grad-slow_grad).abs().max())
    weights=a[...,:4].transpose(1,2);t=tangent(w,weights,m)
    rr=deleted(w,weights,m,t,checkpointed=False);eye=torch.eye(3,device=device,dtype=torch.float64)
    for row in range(4):
        gg,bb=explicit_tangent(w,weights,m,exclude=row)
        # Keep FINAL all-row damping and normalization. Do not recompute eta.
        eta=.001+.001*t['g'].diagonal(dim1=-2,dim2=-1).sum(-1)/3
        minus=w+bounded_step(torch.linalg.solve(gg+(.001+eta)[...,None,None]*eye,-bb))
        from .oracle import scalar_residual
        reference=torch.stack([scalar_residual(minus[0,k],m,0,row) for k in range(4)])[None]
        torch.testing.assert_close(rr[:,:,row],reference,atol=1e-9,rtol=1e-8)
    if not torch.autograd.gradcheck(lambda x:fit(x,m)[0],(logits.detach().requires_grad_(True),),
                                  eps=1e-6,atol=1e-7,rtol=1e-5):
        raise ValueError('Finite fit gradcheck failed')
    # Nonlinear reference is diagnostic approximation-gap evidence, not an
    # equality/independence claim. Require a stationary, finite ordinary fit.
    cpu_values,_=R.tensors(R.fixed_batch(1,4),torch.device('cpu'))
    cpu_m=measurements(cpu_values[1],cpu_values[2],cpu_values[3][:,0].bool())
    nonlinear=nonlinear_fit(cpu_m,torch.ones(4,dtype=torch.float64))
    loo=nonlinear_fit(cpu_m,torch.ones(4,dtype=torch.float64),exclude=0)
    if nonlinear['gradient_norm']>1e-5 or loo['gradient_norm']>1e-5:raise ValueError('Nonlinear reference did not converge')
    return dict(passed=True,cases=cases,conditional_not_producer_certification=True,
        independent_helix_roots=True,analytic_jacobians=True,finite_program_gradients=True,
        explicit_row_deletion=True,gradcheck=True,nonlinear_reference=True,
        maximum_geometry_error=worst,maximum_gradient_error=max_gradient,
        nonlinear_full=nonlinear['w'].tolist(),nonlinear_deleted=loo['w'].tolist())


def activate(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)
        if hasattr(model.mod,'origin_tracking'):
            for module in (model.mod.origin_tracking.output,model.mod.origin_tracking.particle_out):
                module.weight.normal_(std=.02);module.bias.normal_(std=.01)


def active_parity(device,*,amp=False,particles=5):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    slow=build_model(trim=False,checkpointed=False).to(device);slow.load_state_dict(fast.state_dict())
    original_forward=type(slow.mod.origin_tracking).forward
    def oracle_forward(self,h,features,vectors,valid):
        return original_forward(self,h,features,vectors,valid,fit_function=finite_fit)
    slow.mod.origin_tracking.forward=types.MethodType(oracle_forward,slow.mod.origin_tracking)
    values,y=R.tensors(R.fixed_batch(2,particles),device)
    if particles>2:values[3][1,0,-1]=False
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
    if len(active)!=19 or len(native_active)!=32:raise ValueError('Incomplete native/new gradient coverage')
    return dict(passed=True,amp=amp,particles=particles,independent_autograd_finite_fit=True,
        active_parameters=active,native_state_parameters=native_active,
        gradient_tensors=len(gradients[1]),maximum_gradient_error=worst,maximum_gradient_tolerance_ratio=ratio)


def failures(device):
    model,opt,scaler=R.fresh('tracking',device,trim=False)
    values,y=R.tensors(R.fixed_batch(4,7),device)
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    values[1][:,12]=-1
    try:R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda')
    except FloatingPointError:pass
    else:raise ValueError('Invalid tracking data hidden by zero head')
    if opt.step_counter!=0 or any(p.grad is not None or not torch.equal(before[n],p) for n,p in model.named_parameters()):
        raise ValueError('Bad geometry reached backward/optimizer')
    if model._state_pair_cache.stem is not None:raise ValueError('Geometry failure leaked native cache')
    try:solve(-torch.eye(3,dtype=torch.float64,device=device),torch.ones(3,dtype=torch.float64,device=device))
    except FloatingPointError:pass
    else:raise ValueError('Non-SPD solve silently repaired')
    amp_schedule=False
    if device.type=='cuda':
        model,opt,scaler=R.fresh('tracking',device,trim=False)
        values,y=R.tensors(R.fixed_batch(4,7),device)
        before={n:p.detach().clone() for n,p in model.named_parameters()};scale=scaler.get_scale()
        handle=model.mod.origin_tracking.output.weight.register_hook(lambda g:torch.full_like(g,float('inf')))
        try:result=R.step(model,opt,scaler,values,y,0,amp=True)
        finally:handle.remove()
        if result['skipped']!=1 or opt.step_counter!=0 or scaler.get_scale()!=scale/2 or any(not torch.equal(before[n],p) for n,p in model.named_parameters()):
            raise ValueError('Intentional AMP overflow advanced optimizer')
        amp_schedule=True
    return dict(passed=True,invalid_measurement=True,non_spd_rejected=True,amp_skip_schedule=amp_schedule,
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
    model,opt,scaler=R.fresh('tracking',device,trim=False)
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
    handle=model.mod.origin_tracking.register_forward_pre_hook(fail)
    try:
        try:model(*values)
        except ValueError as exc:
            if str(exc)!='injected stage failure':raise
        else:raise ValueError('Exception fixture not exercised')
    finally:handle.remove()
    if model._state_pair_cache.stem is not None:raise ValueError('Cache survived exception')
    return dict(passed=True,amp=amp,multiplicities=tested,two_forwards=True,checkpoint_backward=True,
        permutation=True,batch_isolation_eval=True,exception_cleanup=True,native_calls=calls)

