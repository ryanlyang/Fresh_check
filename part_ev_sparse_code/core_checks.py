"""Small explicit Gram/VJP and smooth finite-difference mechanism proofs."""
import math
import torch
from .coding import CompetitiveCode,finite_code
from . import oracle as O,packets as Q

def transition_margin(base):
    return min(float((base[key].detach()-boundary).abs().min()) for key in ('t1','t2') for boundary in (0.,.01))

def checks(*,packet_root=None):
    generator=torch.Generator().manual_seed(817);records=[]
    for d in (1,3,7):
        for k in (2,5,11):
            x=torch.randn((3,2,d),generator=generator,dtype=torch.float64,requires_grad=True)
            w=torch.randn((k,d),generator=generator,dtype=torch.float64,requires_grad=True)
            rho=torch.full((k,),math.log(math.expm1(.0999)),dtype=torch.float64,requires_grad=True)
            gamma=torch.zeros(2,dtype=torch.float64,requires_grad=True)
            valid=torch.ones((2,3),dtype=torch.bool);valid[1,-1]=False
            dictionary=w/(w.square().sum(-1,keepdim=True)+1e-6).sqrt();threshold=1e-4+torch.logaddexp(rho,torch.zeros_like(rho));steps=.2*gamma.sigmoid()
            mask=valid.T[...,None];masked=torch.where(mask,x,0)
            actual,_=finite_code(masked,dictionary,threshold,steps);actual=torch.where(mask,actual,0)
            reference,_=O.coding(x,w,rho,gamma,valid);gram,_=O.coding(x,w,rho,gamma,valid,gram=True)
            for ref in (reference,gram):Q.close(actual,ref,rtol=1e-8,atol=1e-10)
            objective=torch.linspace(.1,1,actual.numel(),dtype=torch.float64).reshape_as(actual)
            inputs=(x,w,rho,gamma)
            ag=torch.autograd.grad((actual*objective).sum(),inputs,retain_graph=True)
            rg=torch.autograd.grad((reference*objective).sum(),inputs,retain_graph=True)
            gg=torch.autograd.grad((gram*objective).sum(),inputs)
            for a,b,c in zip(ag,rg,gg):
                Q.close(a,b,rtol=1e-7,atol=1e-9);Q.close(a,c,rtol=1e-7,atol=1e-9)
            records.append(dict(d=d,k=k,inputs=[p.detach() for p in inputs],valid=valid,
              actual=actual.detach(),reference=reference.detach(),gram=gram.detach(),
              actual_gradients=[g.detach() for g in ag],reference_gradients=[g.detach() for g in rg],gram_gradients=[g.detach() for g in gg]))
    # Fixed-effective-D hand values and the actual code-input off-diagonal VJP.
    x=torch.ones(1,1,1,dtype=torch.float64);d=torch.ones(2,1,dtype=torch.float64,requires_grad=True)
    lam=torch.full((2,),.1,dtype=torch.float64);eta=torch.full((2,),.1,dtype=torch.float64)
    full,raw=finite_code(x,d,lam,eta);diag,_=finite_code(x,d,lam,eta,mode='diagonal')
    Q.close(raw['c1'],torch.full_like(full,.09),rtol=1e-8,atol=1e-10)
    Q.close(full,torch.full_like(full,.162),rtol=1e-8,atol=1e-10);Q.close(diag,torch.full_like(full,.171),rtol=1e-8,atol=1e-10)
    vjp=torch.autograd.grad(full[0,0,0],raw['c1'])[0]
    Q.close(vjp,torch.tensor([[[.9,-.1]]],dtype=torch.float64),rtol=1e-8,atol=1e-10)
    # Smooth normalized production fixture has a large, measured kink margin.
    w=torch.randn((512,128),generator=generator,dtype=torch.float64)*.005;w[:,0]=torch.where(torch.arange(512)%2==0,1.,-1.)
    module=CompetitiveCode(w).double();u=torch.zeros(1,1,128,dtype=torch.float64);u[...,0]=4;u.requires_grad_();valid=torch.ones(1,1,dtype=torch.bool)
    def fn(x,ww,rr,gg):
        dd=ww/(ww.square().sum(-1,keepdim=True)+1e-6).sqrt()
        out,_=finite_code(x,dd,1e-4+torch.logaddexp(rr,torch.zeros_like(rr)),.2*gg.sigmoid())
        return out
    inputs=(u,module.raw_dictionary,module.threshold_raw,module.step_raw)
    gradcheck=torch.autograd.gradcheck(fn,inputs,eps=1e-6,rtol=1e-3,atol=1e-5,fast_mode=True)
    actual,base=module(u,valid,details=True);Q.close(actual,fn(*inputs),rtol=1e-8,atol=1e-10)
    direction=torch.randn(u.shape,generator=generator,dtype=torch.float64);direction/=direction.norm()
    deriv=(torch.autograd.grad(actual.square().mean(),u)[0]*direction).sum();directional=[]
    margin=transition_margin(base)
    for h in (1e-4,1e-5,1e-6):
        plus,p=module(u+h*direction,valid,details=True);minus,m=module(u-h*direction,valid,details=True)
        perturb=max(float((v-base[key]).detach().abs().max()) for values in (p,m) for key,v in values.items() if key in ('t1','t2'))
        if not margin>max(1e-3,10*perturb):raise ValueError('Finite difference fixture crosses/approaches kink')
        fd=(plus.square().mean()-minus.square().mean())/(2*h);Q.close(fd,deriv,rtol=1e-3,atol=1e-5)
        directional.append(dict(step=h,actual=float(fd.detach()),reference=float(deriv),margin=margin,perturbation=perturb))
    packet=dict(records=records,hand=dict(c1=raw['c1'].detach(),full=full.detach(),diagonal=diag.detach(),vjp=vjp.detach()),
      smooth=dict(inputs=[x.detach() for x in inputs],valid=valid,gradcheck=gradcheck,directional=directional))
    result=dict(passed=True,cases=[[r['d'],r['k']] for r in records],primitive_gradcheck=gradcheck,directional=directional)
    if packet_root is not None:result['packet']=Q.save(packet_root,'probes/math/core.pt',packet,limit=32*2**20)
    return result

def reconstruct(row,root):
    raw=Q.load(root,row['packet'])
    from .restart import compare
    generator=torch.Generator().manual_seed(817)
    if row['cases']!=[[d,k] for d in (1,3,7) for k in (2,5,11)] or row['primitive_gradcheck'] is not True:raise ValueError('Finite-program primitive coverage')
    for r,(d,k) in zip(raw['records'],row['cases']):
        if (r['d'],r['k'])!=(d,k):raise ValueError('Small Gram case identity')
        expected=[torch.randn((3,2,d),generator=generator,dtype=torch.float64),
                  torch.randn((k,d),generator=generator,dtype=torch.float64),
                  torch.full((k,),math.log(math.expm1(.0999)),dtype=torch.float64),torch.zeros(2,dtype=torch.float64)]
        compare(r['inputs'],expected,exact=True)
        valid=torch.ones(2,3,dtype=torch.bool);valid[1,-1]=False;compare(r['valid'],valid,exact=True)
        inputs=[x.clone().requires_grad_() for x in r['inputs']];x,w,rho,gamma=inputs
        ref,_=O.coding(x,w,rho,gamma,r['valid'],gram=True)
        for key in ('actual','reference','gram'):Q.close(r[key],ref,rtol=1e-8,atol=1e-10)
        objective=torch.linspace(.1,1,ref.numel(),dtype=torch.float64).reshape_as(ref)
        grads=torch.autograd.grad((ref*objective).sum(),inputs)
        for bank in ('actual_gradients','reference_gradients','gram_gradients'):
            for a,b in zip(r[bank],grads):Q.close(a,b,rtol=1e-7,atol=1e-9)
    for key,expected in [('c1',.09),('full',.162),('diagonal',.171)]:Q.close(raw['hand'][key],torch.full_like(raw['hand'][key],expected),rtol=1e-8,atol=1e-10)
    Q.close(raw['hand']['vjp'],torch.tensor([[[.9,-.1]]],dtype=torch.float64),rtol=1e-8,atol=1e-10)
    if raw['smooth']['gradcheck'] is not True or raw['smooth']['directional']!=row['directional']:raise ValueError('Smooth primitive result binding')
    w=torch.randn((512,128),generator=generator,dtype=torch.float64)*.005;w[:,0]=torch.where(torch.arange(512)%2==0,1.,-1.)
    x=torch.zeros(1,1,128,dtype=torch.float64);x[...,0]=4
    expected=[x,w,torch.full((512,),math.log(math.expm1(.0999)),dtype=torch.float64),torch.zeros(2,dtype=torch.float64)]
    compare(raw['smooth']['inputs'],expected,exact=True)
    direction=torch.randn(x.shape,generator=generator,dtype=torch.float64);direction/=direction.norm()
    inputs=[p.clone().requires_grad_() for p in expected];valid=torch.ones(1,1,dtype=torch.bool)
    compare(raw['smooth']['valid'],valid,exact=True)
    result,base=O.coding(*inputs,valid)
    derivative=float((torch.autograd.grad(result.square().mean(),inputs[0])[0]*direction).sum())
    margin=transition_margin(base)
    if [d['step'] for d in row['directional']]!=[1e-4,1e-5,1e-6]:raise ValueError('Directional coverage')
    for d in row['directional']:
        if d['margin']<=max(1e-3,10*d['perturbation']) or abs(d['actual']-d['reference'])>1e-5+1e-3*abs(d['reference']):raise ValueError('Directional margin/derivative')
        plus,p=O.coding(inputs[0]+d['step']*direction,*inputs[1:],valid)
        minus,m=O.coding(inputs[0]-d['step']*direction,*inputs[1:],valid)
        fd=float(((plus.square().mean()-minus.square().mean())/(2*d['step'])).detach())
        perturb=max(float((r[key]-base[key]).detach().abs().max()) for r in (p,m) for key in ('t1','t2'))
        if abs(fd-d['actual'])>1e-5+1e-3*abs(fd) or abs(derivative-d['reference'])>1e-5+1e-3*abs(derivative):raise ValueError('Independent finite-difference reconstruction')
        if abs(margin-d['margin'])>1e-10 or abs(perturb-d['perturbation'])>1e-10:raise ValueError('Independent kink margin/perturbation reconstruction')
