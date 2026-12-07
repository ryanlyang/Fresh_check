"""Disposable independent math/active-model oracles; no production authority."""
from copy import deepcopy
import types
import torch
from torch.nn import functional as F
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PARITY,IDENTITY_POLICY
from .regression import fit_projected,normalize,sensitive_dtype
from .model import build_model,head_key
from . import runtime as R

def explicit_refits(keys,values,scores,valid,lam):
    """Independent general solves, direct sums; fixed original n/w/lambda.

    Intended for tiny fixtures only. No PRESS/Sherman-Morrison code is used.
    """
    predictions=[];thetas=[];leverages=[]
    for b in range(len(keys)):
        ids=valid[b].nonzero().flatten();n=len(ids);p=keys.shape[-1]+1
        x=torch.cat((torch.ones_like(keys[b,:,:1]),keys[b]),-1)
        w=(1+.5*scores[b].tanh())/n
        ridge=lam if lam.ndim==0 else lam[b]
        eye=torch.eye(p,device=keys.device,dtype=keys.dtype)
        aa=ridge*eye;cc=torch.zeros(p,values.shape[-1],device=keys.device,dtype=keys.dtype)
        for j in ids:
            aa=aa+w[j]*torch.outer(x[j],x[j]);cc=cc+w[j]*torch.outer(x[j],values[b,j])
        thetas.append(torch.linalg.solve(aa,cc));rows=[];hs=[]
        for i in range(keys.shape[1]):
            if not valid[b,i]:
                rows.append(torch.zeros_like(values[b,i]));hs.append(torch.zeros_like(w[i]));continue
            deleted=ridge*eye;target=torch.zeros_like(cc)
            for j in ids:
                if j!=i:
                    deleted=deleted+w[j]*torch.outer(x[j],x[j])
                    target=target+w[j]*torch.outer(x[j],values[b,j])
            rows.append(x[i]@torch.linalg.solve(deleted,target))
            hs.append(w[i]*(x[i]@torch.linalg.solve(aa,x[i])))
        predictions.append(torch.stack(rows));leverages.append(torch.stack(hs))
    return torch.stack(predictions),torch.stack(thetas),torch.stack(leverages)

def math_checks(device,*,small=False):
    seed_everything(771);cases=[];worst=0.;fit_ratio=0.
    for n in ((1,3) if small else (1,2,3,7,17)):
        for ridge in ((.1,) if small else (.05,.1,.5)):
            for kind in (('random',) if small else ('random','identical','collinear','zero')):
                k=torch.randn(2,n,16,device=device).tanh()/4
                y=F.layer_norm(torch.randn(2,n,32,device=device),(32,))
                if kind=='identical':k=k[:,:1].expand_as(k).clone()
                if kind=='collinear':k=k[:,:1].expand_as(k).clone()+1e-7*torch.randn_like(k)
                if kind=='zero':y.zero_()
                s=8*torch.randn(2,n,device=device);m=torch.ones(2,n,device=device,dtype=torch.bool)
                if n>2:m[1,1::2]=False
                result=fit_projected(k,y,s,m,ridge)
                expected,theta,h=explicit_refits(k.double(),y.double(),s.double(),m,
                                                torch.tensor(ridge,device=device,dtype=torch.float64))
                for actual,target in ((result['prediction'],expected),(result['theta'],theta),(result['leverage'],h)):
                    torch.testing.assert_close(actual.double(),target,rtol=PARITY['fit_rtol'],atol=PARITY['fit_atol'])
                    worst=max(worst,float((actual.double()-target).abs().max()))
                    fit_ratio=max(fit_ratio,float(((actual.double()-target).abs()/(PARITY['fit_atol']+PARITY['fit_rtol']*target.abs())).max()))
                if not bool(result['flags'].all()):raise ValueError('Condition-bounded fit health failed')
                cases.append(dict(n=n,ridge=ridge,kind=kind))
    k=(torch.randn(1,3,2,device=device,dtype=torch.float64)/5).requires_grad_()
    y=torch.randn(1,3,4,device=device,dtype=torch.float64,requires_grad=True)
    s=torch.randn(1,3,device=device,dtype=torch.float64,requires_grad=True)
    lam=torch.tensor(.1,device=device,dtype=torch.float64,requires_grad=True)
    m=torch.tensor([[True,False,True]],device=device)
    p=fit_projected(k,y,s,m,lam)['prediction'];oracle=explicit_refits(k,y,s,m,lam)[0]
    probe=torch.randn_like(p)
    left=torch.autograd.grad((p*probe).sum(),(k,y,s,lam),retain_graph=True)
    right=torch.autograd.grad((oracle*probe).sum(),(k,y,s,lam),retain_graph=True)
    gradient_worst=0.
    for actual,target in zip(left,right):
        torch.testing.assert_close(actual,target,rtol=1e-7,atol=1e-9)
        gradient_worst=max(gradient_worst,float((actual-target).abs().max()))
    direct=torch.autograd.grad(p[0,0].sum(),y,retain_graph=True)[0][0,0]
    if float(direct.abs().max())>1e-10:raise ValueError('Direct deleted target association remains')
    if not torch.autograd.gradcheck(lambda a,b,c,d:fit_projected(a,b,c,m,d)['prediction'],
                                   (k,y,s,lam),fast_mode=True):raise ValueError('Fit gradcheck failed')
    return dict(passed=True,cases=cases,explicit_general_refits=True,gradcheck=True,
                fixed_original_count=True,direct_target_exclusion=True,
                maximum_fit_error=worst,maximum_fit_tolerance_ratio=fit_ratio,
                maximum_gradient_error=gradient_worst)

def activate(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)
        if hasattr(model.mod,'adaptive_regression'):
            for stage in model.mod.adaptive_regression.values():stage.output.weight.normal_(std=.02)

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
    torch.testing.assert_close(outputs[1],outputs[0],rtol=PARITY['forward_rtol'],atol=PARITY['forward_atol'])
    if grads[0].keys()!=grads[1].keys():raise ValueError('Native gradient inventory changed')
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name],grads[0][name],rtol=PARITY['gradient_rtol'],atol=PARITY['gradient_atol'])
    from .restart import compare
    compare(rng[1],rng[0],exact=True)
    state=post_forward_state(states[1],states[0],layout,IDENTITY_POLICY)
    return dict(passed=True,initial_exact=True,post_forward_state=state,native_rng_exact=True,
                shared_gradient_tensors=len(grads[0]),amp=amp)

def oracle_stage(self,hidden,valid):
    """Views/fusion reconstructed independently; deleted fits use general solve."""
    clean=torch.where(valid[...,None],hidden.transpose(0,1),0)
    u=normalize(clean)
    dtype=sensitive_dtype(hidden)
    k=self.key_out(F.gelu(self.key_hidden(u))).to(dtype).tanh()/4
    y=normalize(self.value_out(F.gelu(self.value_hidden(u))))
    scores=self.weight_score(u).squeeze(-1).to(dtype)
    with torch.autocast(hidden.device.type,enabled=False):
        k=torch.where(valid[...,None],k,0);y=torch.where(valid[...,None],y,0)
        lam=.05+.45*self.rho.to(dtype).sigmoid()
        p,_,h=explicit_refits(k,y,scores,valid,lam);e=torch.where(valid[...,None],y-p,0)
        n=valid.sum(-1,keepdim=True).to(dtype)
        phi=torch.cat((p,e,p*e,h[...,None],(n.log()/__import__('math').log(128))[:,None].expand(-1,len(hidden),-1),
                       e.square().mean(-1,keepdim=True).log1p(),p.square().mean(-1,keepdim=True).log1p()),-1)
    z=F.gelu(self.fusion(phi))
    with torch.autocast(hidden.device.type,enabled=False):
        delta=self.output(z.to(dtype))*((n-1)/(n+3))[:,None]
        delta=torch.where(valid[...,None],delta,0)
    return hidden+delta.transpose(0,1).to(hidden.dtype),torch.ones(1,device=hidden.device,dtype=torch.bool),torch.zeros(1,device=hidden.device)

def active_parity(device,*,amp=False,particles=7):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    seed_everything(101);slow=build_model(trim=False,checkpointed=False).to(device)
    slow.load_state_dict(fast.state_dict())
    for stage in slow.mod.adaptive_regression.values():stage.compute=types.MethodType(oracle_stage,stage)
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
        if actual is None or expected is None or not bool(actual.isfinite().all()):
            raise ValueError('Missing/nonfinite active gradient: '+name)
        torch.testing.assert_close(actual,expected,rtol=gr,atol=ga)
        worst=max(worst,float((actual-expected).abs().max()))
        ratio=max(ratio,float(((actual-expected).abs()/(ga+gr*expected.abs())).max()))
        if '.state.' in name and bool(actual.abs().max()>0):native_active.append(name)
        if head_key(name):
            if not bool(actual.abs().max()>0):raise ValueError('Inactive new parameter: '+name)
            active.append(name)
    if len(active)!=28 or len(native_active)!=32:raise ValueError('Missing stage/native state gradients')
    return dict(passed=True,amp=amp,particles=particles,independent_deleted_solves=True,
                active_parameters=active,native_state_parameters=native_active,
                gradient_tensors=len(gradients[1]),maximum_gradient_error=worst,
                maximum_gradient_tolerance_ratio=ratio)

def learning(device):
    model,opt,scaler=R.fresh('regression',device,trim=False)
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
        if gradient_max[n]<=0 or (n.endswith('output.weight') and change<=0):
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
    handle=model.mod.adaptive_regression.after6.register_forward_pre_hook(fail)
    try:
        try:model(*values)
        except ValueError as exc:
            if str(exc)!='injected stage failure':raise
        else:raise ValueError('Exception fixture not exercised')
    finally:handle.remove()
    if model._state_pair_cache.stem is not None:raise ValueError('Cache survived exception')
    return dict(passed=True,amp=amp,multiplicities=tested,two_forwards=True,checkpoint_backward=True,
        permutation=True,batch_isolation_eval=True,exception_cleanup=True,native_calls=calls)

def failures(device):
    seed_everything(21)
    k=torch.zeros(2,3,16,device=device);y=torch.zeros(2,3,32,device=device)
    fit=fit_projected(k,y,torch.zeros(2,3,device=device),torch.ones(2,3,device=device,dtype=torch.bool),-.1)
    if bool(fit['flags'].all()):raise ValueError('Invalid factorization/ridge accepted')
    model,opt,scaler=R.fresh('regression',device,trim=False)
    with torch.no_grad():model.mod.adaptive_regression.after4.rho.fill_(float('nan'))
    values,truth=R.tensors(R.fixed_batch(4,7),device)
    try:R.step(model,opt,scaler,values,truth,0,amp=device.type=='cuda')
    except FloatingPointError:pass
    else:raise ValueError('Invalid fit hidden by native logits')
    if opt.step_counter!=0:raise ValueError('Invalid forward reached optimizer')
    return dict(passed=True,failed_factorization=True,invalid_ridge=True,
                solver_failure_rejected_before_backward=True,optimizer_not_advanced=True)
