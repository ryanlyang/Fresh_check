"""FP64 physical proxies in public px,py,pz,E order, without native-input edits."""
import torch
from .config import SCIENCE as C
from .observations import typed


def finite(value,name):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError('Nonfinite radiation '+name)
    return value


def wrapped(angle):return torch.atan2(angle.sin(),angle.cos())


def coordinates(vectors,valid,*,composite=False):
    if vectors.shape[:-1]!=valid.shape or vectors.shape[-1]!=4 or valid.dtype!=torch.bool:
        raise ValueError('Unaligned physical vectors/mask')
    p=vectors.double();dummy=p.new_tensor([1.,0.,0.,1.])
    p=torch.where(valid[...,None],p,dummy)
    finite(p,'valid vector');energy=p[...,3];norm=torch.linalg.vector_norm(p[...,:3],dim=-1)
    finite(norm,'spatial norm')
    if bool((valid&(energy<0)).any()):raise FloatingPointError('Negative valid energy')
    tol=C['composite_causal_rtol'] if composite else C['input_causal_rtol']
    scale=torch.maximum(norm,energy).clamp_min(1e-9)
    if bool((valid&((norm-energy)>tol*scale)).any()):
        raise FloatingPointError('Spacelike radiation '+('composite' if composite else 'input'))
    lifted=valid&(energy<norm)
    proxy_energy=torch.maximum(energy,norm)
    proxy=torch.cat((p[...,:3],proxy_energy[...,None]),-1)
    pt=torch.linalg.vector_norm(p[...,:2],dim=-1)
    finite(proxy,'causal proxy');finite(pt,'transverse momentum')
    usable=valid&(pt>=C['minimum_pt'])
    safe=torch.where(usable[...,None],proxy,dummy)
    # Reuse the norm that defined the causal lift. Repacking changes strides;
    # a second reduction may round one ULP higher at a lightlike boundary.
    # Using the original norm also keeps lift and mass derivatives coherent.
    # This is not a mass clamp: materially spacelike inputs were rejected above.
    safe_energy=torch.where(usable,proxy_energy,torch.ones_like(energy))
    safe_norm=torch.where(usable,norm,torch.ones_like(norm))
    mass2=(safe_energy-safe_norm)*(safe_energy+safe_norm)
    if bool((mass2<0).any()):raise FloatingPointError('Negative proxy mass square')
    finite(mass2,'mass square')
    transverse2=safe[...,0].square()+safe[...,1].square()+mass2
    y=torch.asinh(safe[...,2]/transverse2.sqrt());phi=torch.atan2(safe[...,1],safe[...,0])
    finite(y,'rapidity');finite(phi,'azimuth')
    return dict(p=torch.where(valid[...,None],proxy,torch.zeros_like(proxy)),
        pt=torch.where(usable,pt,torch.zeros_like(pt)),
        y=torch.where(usable,y,torch.zeros_like(y)),phi=torch.where(usable,phi,torch.zeros_like(phi)),
        mass2=torch.where(usable,mass2,torch.zeros_like(mass2)),usable=usable,lifted=lifted)


def distance(y1,p1,y2,p2):
    dy=y1-y2;dp=p1-p2
    return finite(2*torch.sinh(dy/2).square()+2*torch.sin(dp/2).square(),'angular kernel distance')


def chart_distance(y1,p1,y2,p2):return (y1-y2).square()+wrapped(p1-p2).square()


def prepare(vectors,valid):
    g=coordinates(vectors,valid)
    jet=coordinates((g['p']*g['usable'][...,None]).sum(1),g['usable'].any(-1),composite=True)
    g.update(n=g['usable'].sum(-1),total_pt=g['pt'].sum(-1),jet=jet)
    g['z']=g['pt']/torch.where(g['total_pt']>0,g['total_pt'],torch.ones_like(g['total_pt']))[:,None]
    g['supported']=(g['n']>=3)&jet['usable']
    typed('geometry',g['y'])
    return g


def normalized(logits,allowed,dim=-1):
    """Zero empty rows, without evaluating a softmax of all minus infinity."""
    allowed=allowed.expand_as(logits);any_live=allowed.any(dim,keepdim=True)
    safe=torch.where(allowed,logits,torch.full_like(logits,-torch.inf))
    safe=torch.where(any_live,safe,torch.zeros_like(safe))
    logs=safe-torch.logsumexp(safe,dim=dim,keepdim=True)
    probabilities=torch.where(allowed,logs.exp(),torch.zeros_like(logs))
    logs=torch.where(allowed,logs,torch.zeros_like(logs))
    error=(probabilities.sum(dim,keepdim=True)-any_live.to(logits.dtype)).abs()
    if bool((error>1e-10).any()):raise FloatingPointError('Radiation normalization residual')
    finite(probabilities,'probabilities');finite(logs,'valid log probabilities')
    return probabilities,logs
