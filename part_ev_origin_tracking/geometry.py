"""Conditional perigee observation map, NOT a certified JetClass producer map.

Positions in mm, momenta in GeV; all physical arithmetic and derivatives FP64.
"""
from dataclasses import dataclass
import torch
from .config import SCIENCE as C
from .observations import typed


@dataclass
class Measurements:
    u: torch.Tensor
    normal: torch.Tensor
    cot: torch.Tensor
    curvature: torch.Tensor
    observed: torch.Tensor
    scale: torch.Tensor
    usable: torch.Tensor
    eligible: torch.Tensor
    valid: torch.Tensor
    jet_direction: torch.Tensor


def measurements(features,vectors,valid):
    """Only existing processed inputs. Sanitize excluded entries BEFORE arithmetic."""
    f=features.transpose(1,2).double();p=vectors.transpose(1,2).double()
    if f.shape[:2]!=valid.shape or f.shape[-1]!=17 or p.shape!=(*valid.shape,4):
        raise ValueError('Unaligned native measurements')
    live=f[valid];vp=p[valid]
    if (not bool(torch.isfinite(live).all() and torch.isfinite(vp).all())
            or not bool((vp[:,3]>=0).all())
            or not bool(((live[:,5]==0)|(live[:,5]==1)|(live[:,5]==-1)).all())
            or not bool(((live[:,[11,13]].abs()<=1)).all())
            or not bool(((live[:,[12,14]]>=0)&(live[:,[12,14]]<=1)).all())):
        raise FloatingPointError('Invalid native tracking/direction inputs; no geometry repair')
    f=torch.where(valid[...,None],f,torch.zeros_like(f))
    p=torch.where(valid[...,None],p,torch.zeros_like(p))
    charge=f[...,5];pt=torch.linalg.vector_norm(p[...,:2],dim=-1)
    usable=(f[...,[12,14]]>0)&(f[...,[12,14]]<1)&valid[...,None]
    eligible=valid&(charge.abs()==1)&(pt>=C['minimum_pt_gev'])&usable.any(-1)
    safe_pt=torch.where(eligible,pt,torch.ones_like(pt))
    spatial=torch.where(eligible[...,None],p[...,:3],torch.zeros_like(p[...,:3]))
    u=torch.stack((spatial[...,0]/safe_pt,spatial[...,1]/safe_pt,torch.zeros_like(pt)),-1)
    normal=torch.stack((u[...,1],-u[...,0],torch.zeros_like(pt)),-1)
    cot=spatial[...,2]/safe_pt
    curvature=torch.where(eligible,.299792458*C['field_tesla']*charge/(1000*safe_pt),torch.zeros_like(pt))
    observed=torch.where(eligible[...,None],f[...,[11,13]],torch.zeros_like(f[...,[11,13]]))
    errors=torch.where(eligible[...,None]&usable,f[...,[12,14]],torch.zeros_like(observed))
    b=errors.tanh()
    # All denominators stay positive (|b|<tanh(1)); no atanh of clipped data.
    plus=(observed+b)/(1+observed*b);minus=(observed-b)/(1-observed*b)
    scale=(C['scale_floor']**2+((plus-minus)/2).square()).sqrt()
    q=usable&eligible[...,None]
    jet=p[...,:3].sum(1);norm=torch.linalg.vector_norm(jet,dim=-1,keepdim=True)
    direction=jet/norm.clamp_min(1e-9)
    typed('measurements',observed)
    return Measurements(u,normal,cot,curvature,observed,scale,q,eligible,valid,direction)


def position(w):
    norm2=w.square().sum(-1,keepdim=True);den=(1+norm2).sqrt()
    v=C['radius_mm']*w/den
    eye=torch.eye(3,dtype=w.dtype,device=w.device)
    jac=C['radius_mm']*(eye/den[...,None]-w[...,None]*w[...,None,:]/den[...,None].pow(3))
    return v,jac


def asinc(z):
    small=z.abs()<1e-3
    safe=torch.where(small,torch.full_like(z,.1),z)
    exact=safe.asin()/safe
    a=z.square();series=1+a/6+3*a.square()/40+5*a.pow(3)/112
    return torch.where(small,series,exact)


def physical(v,u,normal,cot,curvature):
    x=(u*v).sum(-1);y=(normal*v).sum(-1);z=curvature*x
    if not bool((z.abs()<.115).all()):raise FloatingPointError('Conditional helix domain exceeded')
    root=(1-z.square()).sqrt()
    d0=y-curvature*x.square()/(1+root)
    dz=v[...,2]-cot*x*asinc(z)
    ez=torch.tensor([0.,0.,1.],dtype=v.dtype,device=v.device)
    jac=torch.stack((normal-(curvature*x/root)[...,None]*u,ez-(cot/root)[...,None]*u),-2)
    return torch.stack((d0,dz),-1),jac


def positive_c2(x):
    h=C['censor_transition'];u=(x/h).clamp(0,1)
    value=torch.where(x<=0,torch.zeros_like(x),torch.where(x<h,h*(u.pow(3)-u.pow(4)/2),x-h/2))
    slope=torch.where(x<=0,torch.zeros_like(x),torch.where(x<h,u.square()*(3-2*u),torch.ones_like(x)))
    return value,slope


def residual(w,m,*,rows=False):
    """w [B,K,3]; residual [B,K,N,2], analytic Jacobian [...,2,3]."""
    v,dv=position(w)
    vv=v if rows else v[:,:,None]
    jj=dv if rows else dv[:,:,None]
    d,jphys=physical(vv,m.u[:,None],m.normal[:,None],m.cot[:,None],m.curvature[:,None])
    prediction=d.tanh();t=m.observed[:,None];scale=m.scale[:,None]
    upper,du=positive_c2(C['saturation']-prediction)
    lower,dl=positive_c2(prediction+C['saturation'])
    r=torch.where(t>=C['saturation'],-upper,torch.where(t<=-C['saturation'],lower,prediction-t))/scale
    slope=torch.where(t>=C['saturation'],du,torch.where(t<=-C['saturation'],dl,torch.ones_like(t)))
    jac=(slope*(1-prediction.square())/scale)[...,None]*(jphys@jj)
    q=m.usable[:,None]
    return typed('residuals',torch.where(q,r,torch.zeros_like(r))),torch.where(q[...,None],jac,torch.zeros_like(jac))


def robust(r):
    root=(1+r.square()/4).sqrt()
    # Rationalized pseudo-Huber avoids cancellation near zero.
    return r.square()/(root+1),1/root
