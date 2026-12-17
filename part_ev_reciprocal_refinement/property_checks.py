"""Analytic/scalar edge-domain and complete three-macro witnesses."""
import torch
from . import core_checks as C,energy as E,packets as Q
from .refinement import force,two_steps

KINDS=('zero','tiny','large','identical','opposite','zero_P','zero_T','huge_bias','poisoned_padding')

def inputs(kind):
    xs,v=C.inputs((4,1,2,5,7,1770,False));xs=list(xs)
    with torch.no_grad():
        if kind in ('zero','tiny','large'):xs[0].mul_({'zero':0.,'tiny':1e-3,'large':1e3}[kind])
        elif kind=='identical':xs[0][:]=xs[0][:,:1]
        elif kind=='opposite':xs[0][:,1]=-xs[0][:,0]
        elif kind=='zero_P':xs[3].zero_()
        elif kind=='zero_T':xs[4].zero_()
        elif kind=='huge_bias':xs[2].mul_(1e3)
        elif kind=='poisoned_padding':
            xs[0][~v]=float('nan');xs[1][~v]=float('nan');xs[2].masked_fill_(~(v[:,None,:,None]&v[:,None,None,:]),float('nan'))
        else:raise ValueError('Unknown fixed edge case')
    return tuple(xs),v

def case(kind):
    xs,v=inputs(kind);g=force(*xs[:3],v,*xs[3:]);ref=E.scalar_force(*xs[:3],v,*xs[3:])
    y=two_steps(*xs[:3],v,*xs[3:]);r=E.finite_program(*xs[:3],v,*xs[3:])
    ga=torch.autograd.grad(C.weighted(y),xs);gr=torch.autograd.grad(C.weighted(r),xs)
    Q.close(g,ref,rtol=1e-7,atol=1e-9);Q.close(y,r,rtol=1e-8,atol=1e-10)
    for a,b in zip(ga,gr):Q.close(a,b,rtol=1e-7,atol=1e-9)
    if y[~v].count_nonzero() or ga[0][~v].count_nonzero() or ga[1][~v].count_nonzero():raise ValueError('Padded state/gradient leakage')
    return dict(force=g.detach(),output=y.detach(),gradients=ga)

def three():
    xs,v=C.inputs((4,1,2,5,3,4291,True));x,a,b,P,T,t,q=xs
    copies=[tuple(z.detach().clone().requires_grad_() for z in (P,T,t,q)) for _ in range(2)]
    leaves=(*xs,*copies[0],*copies[1]);actual=x;expected=x
    for pars in ((P,T,t,q),*copies):
        actual=two_steps(actual,a,b,v,*pars);expected=E.finite_program(expected,a,b,v,*pars)
    ga=torch.autograd.grad(C.weighted(actual),leaves);ge=torch.autograd.grad(C.weighted(expected),leaves)
    Q.close(actual,expected,rtol=1e-8,atol=1e-10)
    for a,b in zip(ga,ge):
        Q.close(a,b,rtol=1e-7,atol=1e-9)
        if float(b.norm())<=1e-12:raise ValueError('Disconnected three-macro/anchor/bias/normalization route')
    return dict(output=actual.detach(),gradients=ga)

def finite_energy():
    values=[]
    for scale in (0.,1e-3,1.,1e3):
        xs,v=C.inputs((4,1,2,5,3,1770,False));x,a,b,P,T,t,q=xs;x=x*scale
        y=two_steps(x,a,b,v,P,T,t,q)
        values.append([float(E.potential(x,a,b,v,P,T,t,q).detach()),float(E.potential(y,a,b,v,P,T,t,q).detach())])
    if not any(b>a for a,b in values) or not any(b<a for a,b in values):raise ValueError('Finite-step energy examples do not show both signs')
    return values

def checks():return dict(cases={k:case(k) for k in KINDS},three=three(),energy_changes=finite_energy())

def reconstruct(raw):
    expected=checks()
    if set(raw)!=set(expected) or set(raw['cases'])!=set(KINDS):raise ValueError('Edge-domain/three-macro coverage')
    def tensors(a,b):
        if isinstance(b,torch.Tensor):Q.close(a,b,rtol=1e-7,atol=1e-9)
        elif isinstance(b,dict):
            if a.keys()!=b.keys():raise ValueError('Property witness keys')
            for k in b:tensors(a[k],b[k])
        elif isinstance(b,(tuple,list)):
            if len(a)!=len(b):raise ValueError('Property witness lengths')
            for x,y in zip(a,b):tensors(x,y)
        elif a!=b:raise ValueError('Property witness scalar')
    tensors(raw,expected)
