"""Native identity, active finite-program gradients, health and trainability probes."""
from copy import deepcopy
from contextlib import nullcontext
import types
from unittest.mock import patch
import torch
from torch.nn import functional as F
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PARITY,IDENTITY_POLICY
from .fixtures import KINDS,view_fixture,isotropic_fixture
from .mathematical import math_checks,collision
from . import matrix_root as NS,oracle as O,runtime as R
from .model import build_model,head_key


def activate(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)
        if hasattr(model.mod,'covariance'):
            model.mod.covariance.output.weight.normal_(std=.02);model.mod.covariance.output.bias.normal_(std=.01)
            model.mod.covariance.scorer.weight.normal_(std=.1);model.mod.covariance.scorer.bias.fill_(.03)


def active_parity(device,*,amp=False,particles=7):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    slow=build_model(trim=False,checkpointed=False).to(device);slow.load_state_dict(fast.state_dict())
    def oracle_forward(self,h,z,valid):return self.forward_details(h,z,valid,core=O.torch_core)[0]
    slow.mod.covariance.forward=types.MethodType(oracle_forward,slow.mod.covariance)
    values,y=R.tensors(R.fixed_batch(4,particles),device)
    if particles>3:values[3][1,0,1::2]=False
    outputs=[];gradients=[]
    for model in (slow,fast):
        model.train();seed_everything(883)
        with model_precision(model,device,training=amp):
            pred=model(*values);F.cross_entropy(pred.float(),y).backward()
        outputs.append(pred.detach());gradients.append({n:p.grad for n,p in model.named_parameters()})
    vr,va=(2e-3,2e-3) if amp else (2e-4,2e-5);gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
    torch.testing.assert_close(outputs[1],outputs[0],rtol=vr,atol=va)
    ratio=0.;worst=0.;worst_path='exact';active=[];native=[];bias=[]
    for name,actual in gradients[1].items():
        expected=gradients[0][name]
        if actual is None or expected is None or not bool(actual.isfinite().all()):raise ValueError('Missing/nonfinite gradient: '+name)
        torch.testing.assert_close(actual,expected,rtol=gr,atol=ga)
        ratio=max(ratio,float(((actual-expected).abs()/(ga+gr*expected.abs())).max()))
        error=float((actual-expected).abs().max())
        if error>worst:worst=error;worst_path=name
        if '.state.' in name and bool(actual.abs().max()>0):native.append(name)
        if '.embed.heads.' in name and bool(actual.abs().max()>0):bias.append(name)
        if head_key(name):
            if not bool(actual.abs().max()>0):raise ValueError('Inactive covariance parameter: '+name)
            active.append(name)
    if len(active)!=20 or len(native)!=32 or not all(any(f'.heads.{i}.' in n for n in bias) for i in range(8)):
        raise ValueError('Incomplete native/new/bias gradient inventory')
    return dict(passed=True,amp=amp,independent_finite_program=True,active_parameters=active,
        native_state_parameters=native,native_bias_parameters=bias,gradient_tensors=len(gradients[1]),
        maximum_gradient_error=worst,maximum_gradient_tolerance_ratio=ratio,worst_gradient_path=worst_path)


def failures(device):
    model,opt,scaler=R.fresh('covariance',device,trim=False);values,y=R.tensors(R.fixed_batch(4,7),device)
    def reject(action):
        before={n:p.detach().clone() for n,p in model.named_parameters()}
        with action:
            try:R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda')
            except FloatingPointError:pass
            else:raise ValueError('Invalid covariance forward reached backward')
        if opt.step_counter or any(p.grad is not None or not torch.equal(before[n],p) for n,p in model.named_parameters()):
            raise ValueError('Forward failure advanced optimizer/gradients')
        if model._state_pair_cache.stem is not None:raise ValueError('Cache survived core failure')
    def invalid(_m,_a,out):return out*float('inf')
    handle=model.mod.covariance.view_out.register_forward_hook(invalid)
    try:reject(nullcontext())
    finally:handle.remove()
    handle=model.mod.covariance.scorer.register_forward_hook(invalid)
    try:reject(nullcontext())
    finally:handle.remove()
    original=NS.root
    def broken(s,**kw):return original(s*float('nan'),**kw)
    reject(patch.object(NS,'root',broken))
    def wrong(s,**kw):return original(-s,**kw)
    reject(patch.object(NS,'root',wrong))
    amp_schedule=False
    if device.type=='cuda':
        before={n:p.detach().clone() for n,p in model.named_parameters()};scale=scaler.get_scale()
        handle=model.mod.covariance.output.weight.register_hook(lambda g:torch.full_like(g,float('inf')))
        try:result=R.step(model,opt,scaler,values,y,0,amp=True)
        finally:handle.remove()
        if (result['skipped']!=1 or opt.step_counter!=0 or scaler.get_scale()!=scale/2
                or any(not torch.equal(before[n],p) for n,p in model.named_parameters())):
            raise ValueError('AMP overflow advanced optimizer or lost skip accounting')
        amp_schedule=True
    return dict(passed=True,invalid_neural=True,invalid_score=True,invalid_matrix=True,invalid_spd=True,
        amp_skip_schedule=amp_schedule,forward_failure_rejected_before_backward=True,optimizer_not_advanced=True)


def adversarial_stress(device,*,events=512,particles=128):
    from .diagnostics import memory
    model,opt,scaler=R.fresh('covariance',device,trim=False);activate(model);rows=[]
    for index,kind in enumerate(('rank_one','isotropic','constant','floor_dominated','maximal_trace')):
        if R.stopped():raise TimeoutError('Incomplete adversarial matrix stress')
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        values,y=R.tensors(R.fixed_batch(events,particles),device)
        if kind=='isotropic':x,_,_=isotropic_fixture(device,n=particles)
        else:x,_,_=view_fixture(particles,kind,device)
        x=x.float().expand(events,-1,-1)
        head=model.mod.covariance;original=head.project
        def projected(h,valid):
            # Explicit projected-pattern stress, not active projection-gradient evidence.
            return x+original(h,valid)*0
        with torch.no_grad():head.scorer.weight.zero_();head.scorer.bias.zero_()
        with patch.object(head,'project',projected):
            result=R.step(model,opt,scaler,values,y,index,amp=device.type=='cuda')
        if result['skipped']:raise ValueError('Adversarial matrix stress did not settle')
        R.synchronize(device)
        observed=(dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device),
                       host=memory()) if device.type=='cuda' else None)
        rows.append(dict(kind=kind,covariance_health=result['covariance_health'],loss=result['loss'],skipped=0,
            memory=observed,scope='full_native_model_declared_projected_pattern_not_projection_gradient_evidence'))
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
    model,opt,scaler=R.fresh('covariance',device,trim=False)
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
    handle=model.mod.covariance.register_forward_pre_hook(fail)
    try:
        try:model(*values)
        except ValueError as exc:
            if str(exc)!='injected stage failure':raise
        else:raise ValueError('Exception fixture not exercised')
    finally:handle.remove()
    if model._state_pair_cache.stem is not None:raise ValueError('Cache survived exception')
    return dict(passed=True,amp=amp,multiplicities=tested,two_forwards=True,checkpoint_backward=True,
        permutation=True,batch_isolation_eval=True,exception_cleanup=True,native_calls=calls)
