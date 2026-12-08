"""Independent physical, finite-program, active-model and trainability probes."""
from copy import deepcopy
import types
from unittest.mock import patch
import math
import numpy as np
import torch
from torch.nn import functional as F
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PARITY,IDENTITY_POLICY
from .geometry import prepare,distance
from .axes import refine
from .antenna import tile,PAIRS
from .oracle import core,scalar_kernels
from .model import build_model,head_key
from . import runtime as R
from .proxy_checks import check as proxy_check

KINDS=('ordinary','coincident','duplicate','masked','soft','null_pt','roundoff')

def fixture(n,kind,device):
    values,_=R.tensors(R.fixed_batch(1,n),device);p=values[2]
    if kind=='coincident':
        p[:,0]=1;p[:,1]=0;p[:,2]=.2;p[:,3]=2
    if kind=='duplicate' and n>1:p[:,:,-1]=p[:,:,-2]
    if kind=='masked' and n>1:values[3][:,0,1::2]=False
    if kind=='soft':p[:,:,-1]*=1e-6
    if kind=='null_pt':p[:,0,-1]=0;p[:,1,-1]=0;p[:,2,-1]=1;p[:,3,-1]=1
    if kind=='roundoff':p[:,3]=p[:,:3].norm(dim=1)*(1-4e-6)
    return values

def fast_core(x,p,valid,*,checkpointed=False):
    g=prepare(p,valid);a=refine(x,g,checkpointed=checkpointed)
    f,gate,mass,_=tile(x,g,a,PAIRS)
    return a,f,gate,mass

def collision():
    from scipy.optimize import brentq
    delta=.02
    ref=scalar_kernels(0.,-.4,0.,.4,0.,0.,delta)
    phi=brentq(lambda t:scalar_kernels(0.,-.4,0.,.4,.2,t,delta)[1]-ref[1],0.,.4,xtol=1e-14)
    other=scalar_kernels(0.,-.4,0.,.4,.2,phi,delta)
    if abs(ref[1]-other[1])>1e-10 or abs(ref[2]-other[2])<.05:
        raise ValueError('Equal-additive antenna collision fixture failed')
    return dict(passed=True,additive=[ref[1],other[1]],relative=[ref[2],other[2]],
                emission_coordinates=[[0.,0.],[.2,phi]],delta=delta)


def amplitude_probe(device):
    proof=collision();values=[]
    for y,phi in proof['emission_coordinates']:
        v=torch.tensor([[[math.cos(phi),math.sin(phi),math.sinh(y),math.cosh(y)]]],
                       device=device,dtype=torch.float64)
        g=prepare(v,torch.ones(1,1,device=device,dtype=torch.bool))
        aa=dict(y=v.new_tensor([[0.,0.,0.,0.]]),phi=v.new_tensor([[-.4,.4,0.,0.]]),
            active=torch.tensor([[True,True,False,False]],device=device),
            support=v.new_tensor([[10.,10.,0.,0.]]),neff=v.new_tensor([[1.,1.,0.,0.]]),
            c=v.new_zeros(1,4,32),m=v.new_tensor([[[.5,.5,0.,0.]]]),
            supported=torch.tensor([False],device=device))
        _,_,_,details=tile(v.new_zeros(1,1,32),g,aa,((0,1),))
        torch.testing.assert_close(details['pi_a'],torch.ones_like(details['pi_a']),atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(details['pi_i'],details['pi_a'],atol=1e-12,rtol=1e-12)
        value=float(details['relative'][0,0,0,0]);values.append(value)
    if max(abs(a-b) for a,b in zip(values,proof['relative']))>1e-10 or abs(values[0]-values[1])<.05:
        raise ValueError('Normalized distributions lost required relative-amplitude evidence')
    return dict(passed=True,normalized_patterns_identical=True,relative=values,
                fixed_axes_single_observed_radiator=True)

def math_checks(device,*,small=False):
    seed_everything(771);cases=[];worst=0.;gworst=0.
    for n in ((1,3) if small else (1,2,3,7,17,128)):
        for kind in KINDS:
            values=fixture(n,kind,device)
            x=(torch.randn(1,n,32,device=device,dtype=torch.float64)*.1).requires_grad_()
            a,f,gate,mass=fast_core(x,values[2].transpose(1,2),values[3][:,0])
            grad=torch.autograd.grad(f.square().mean()+gate.sum()+mass.sum(),x)[0]
            if not bool(grad.isfinite().all()):raise ValueError('Nonfinite boundary gradient')
            if kind=='coincident' and bool(gate.any()):raise ValueError('Coincident support not zero')
            if n<=2 and bool(gate.any()):raise ValueError('Small-jet support not zero')
            if kind=='ordinary' and n in (3,7):
                b,ref,rg,rm=core(x,values[2].transpose(1,2),values[3][:,0])
                for l,r in ((f,ref),(gate,rg),(mass,rm),(a['p'],b['p'])):
                    torch.testing.assert_close(l,r,atol=1e-9,rtol=1e-8)
                    worst=max(worst,float((l-r).detach().abs().max()))
            cases.append(dict(n=n,kind=kind,finite_gradient=True))
    values=fixture(5,'ordinary',device);valid=values[3][:,0]
    p=values[2].transpose(1,2).double().requires_grad_()
    x=(torch.randn(1,5,32,device=device,dtype=torch.float64)*.1).requires_grad_()
    _,f,g,m=fast_core(x,p,valid);_,sf,sg,sm=core(x,p,valid)
    probe=torch.randn_like(f)
    left=torch.autograd.grad((f*probe).sum()+g.sum()+m.sum(),(x,p))
    right=torch.autograd.grad((sf*probe).sum()+sg.sum()+sm.sum(),(x,p))
    for l,r in zip(left,right):
        torch.testing.assert_close(l,r,atol=1e-8,rtol=1e-6);gworst=max(gworst,float((l-r).abs().max()))
    def check(xx,pp):return fast_core(xx,pp,valid)[1]
    if not torch.autograd.gradcheck(check,(x,p),eps=1e-6,atol=1e-8,rtol=1e-6,fast_mode=True):
        raise ValueError('Attached geometry/refinement/kernel gradcheck failed')
    col=collision()
    # Direct angular identity at ordinary points, independent null four-vectors.
    for ya,pa,yb,pb in ((.1,.2,-.3,.6),(1.,3.,-.4,-3.),(0.,0.,.01,.02)):
        q=lambda y,t:np.array([math.cosh(y),math.cos(t),math.sin(t),math.sinh(y)])
        aa=q(ya,pa);bb=q(yb,pb);dot=aa[0]*bb[0]-np.dot(aa[1:],bb[1:])
        actual=float(distance(x.new_tensor(ya),x.new_tensor(pa),x.new_tensor(yb),x.new_tensor(pb)))
        if abs(dot-actual)>1e-12:raise ValueError('Null Minkowski/cylinder identity')
    return dict(passed=True,cases=cases,independent_scalar_program=True,physical_identities=True,
        finite_program_gradients=True,gradcheck=True,equal_additive_collision=col,
        normalization_amplitude=amplitude_probe(device),maximum_value_error=worst,maximum_gradient_error=gworst,
        proxy_consistency=proxy_check(device))

def activate(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)
        if hasattr(model.mod,'radiation'):
            model.mod.radiation.output.weight.normal_(std=.02)
            model.mod.radiation.output.bias.normal_(std=.01)

def active_parity(device,*,amp=False,particles=7):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    slow=build_model(trim=False,checkpointed=False).to(device);slow.load_state_dict(fast.state_dict())
    def oracle_forward(self,h,z,v,valid):return self.forward_details(h,z,v,valid,core=core)[0]
    slow.mod.radiation.forward=types.MethodType(oracle_forward,slow.mod.radiation)
    values,y=R.tensors(R.fixed_batch(4,particles),device)
    if particles>3:values[3][1,0,1::2]=False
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
    for name,actual in gradients[1].items():
        expected=gradients[0][name]
        if actual is None or expected is None or not bool(actual.isfinite().all()):raise ValueError('Missing/nonfinite gradient: '+name)
        torch.testing.assert_close(actual,expected,rtol=gr,atol=ga)
        worst=max(worst,float((actual-expected).abs().max()))
        ratio=max(ratio,float(((actual-expected).abs()/(ga+gr*expected.abs())).max()))
        if '.state.' in name and bool(actual.abs().max()>0):native_active.append(name)
        if head_key(name):
            if not bool(actual.abs().max()>0):raise ValueError('Inactive active-probe parameter: '+name)
            active.append(name)
    if len(active)!=16 or len(native_active)!=32:raise ValueError('Incomplete native/new gradient coverage')
    return dict(passed=True,amp=amp,particles=particles,independent_finite_program=True,
        active_parameters=active,native_state_parameters=native_active,gradient_tensors=len(gradients[1]),
        maximum_gradient_error=worst,maximum_gradient_tolerance_ratio=ratio)

def failures(device):
    from . import head as head_module
    model,opt,scaler=R.fresh('radiation',device,trim=False)
    values,y=R.tensors(R.fixed_batch(4,7),device)
    def reject(action):
        before={n:p.detach().clone() for n,p in model.named_parameters()}
        with action:
            try:R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda')
            except FloatingPointError:pass
            else:raise ValueError('Invalid physical/branch forward reached backward')
        if opt.step_counter or any(p.grad is not None or not torch.equal(before[n],p) for n,p in model.named_parameters()):
            raise ValueError('Forward failure advanced optimizer or gradients')
        if model._state_pair_cache.stem is not None:raise ValueError('Cache survived physical failure')
    from contextlib import nullcontext
    original=values[2].clone();values[2][:,3]=0
    reject(nullcontext());values[2].copy_(original)
    def invalid(_module,_inputs,output):return output*float('nan')
    handle=model.mod.radiation.view_out.register_forward_hook(invalid)
    try:reject(nullcontext())
    finally:handle.remove()
    original_tile=head_module.tile
    def broken(*a,**kw):
        f,g,m,d=original_tile(*a,**kw)
        return f*float('nan'),g,m,d
    reject(patch.object(head_module,'tile',broken))
    amp_schedule=False
    if device.type=='cuda':
        before={n:p.detach().clone() for n,p in model.named_parameters()};scale=scaler.get_scale()
        handle=model.mod.radiation.output.weight.register_hook(lambda g:torch.full_like(g,float('inf')))
        try:result=R.step(model,opt,scaler,values,y,0,amp=True)
        finally:handle.remove()
        if (result['skipped']!=1 or opt.step_counter!=0 or scaler.get_scale()!=scale/2
                or any(not torch.equal(before[n],p) for n,p in model.named_parameters())):
            raise ValueError('AMP overflow advanced optimizer or lost skip accounting')
        amp_schedule=True
    return dict(passed=True,invalid_physics=True,invalid_neural=True,invalid_kernel=True,
                amp_skip_schedule=amp_schedule,forward_failure_rejected_before_backward=True,optimizer_not_advanced=True)


def adversarial_stress(device,*,events=512,particles=128):
    from .diagnostics import memory
    model,opt,scaler=R.fresh('radiation',device,trim=False);activate(model);rows=[]
    for index,kind in enumerate(('duplicate','coincident','soft','null_pt','roundoff')):
        if R.stopped():raise TimeoutError('Incomplete adversarial physical stress')
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        values,y=R.tensors(R.fixed_batch(events,particles),device)
        physical=fixture(particles,kind,device)[2]
        values[2]=physical.expand(events,-1,-1).contiguous()
        result=R.step(model,opt,scaler,values,y,index,amp=device.type=='cuda')
        if result['skipped'] or result['physics']['direction_failures']:
            raise ValueError('Adversarial full-capacity stress did not settle')
        if kind=='coincident' and result['physics']['supported_pairs']:
            raise ValueError('Degenerate full-capacity correction not zero')
        R.synchronize(device)
        observed_memory=(dict(allocated=torch.cuda.max_memory_allocated(device),
            reserved=torch.cuda.max_memory_reserved(device),host=memory()) if device.type=='cuda' else None)
        rows.append(dict(kind=kind,physics=result['physics'],loss=result['loss'],skipped=result['skipped'],
                         memory=observed_memory))
    return dict(passed=True,events=events,particles=particles,cases=rows)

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
    model,opt,scaler=R.fresh('radiation',device,trim=False)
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
    handle=model.mod.radiation.register_forward_pre_hook(fail)
    try:
        try:model(*values)
        except ValueError as exc:
            if str(exc)!='injected stage failure':raise
        else:raise ValueError('Exception fixture not exercised')
    finally:handle.remove()
    if model._state_pair_cache.stem is not None:raise ValueError('Cache survived exception')
    return dict(passed=True,amp=amp,multiplicities=tested,two_forwards=True,checkpoint_backward=True,
        permutation=True,batch_isolation_eval=True,exception_cleanup=True,native_calls=calls)


