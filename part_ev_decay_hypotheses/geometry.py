"""FP64 conserved soft momenta and regularized, explicitly ordered descriptors."""
from typing import NamedTuple
import math
import torch
from .scopes import scope
from .precision import observe

MU=.001

def root(x):
    nonnegative=x.clamp_min(0)
    return nonnegative/(torch.sqrt(nonnegative+MU**2)+MU)

def mass2(p):return p[...,3].square()-p[...,:3].square().sum(-1)
def mass(p):return root(mass2(p))
def pt(p):return root(p[...,:2].square().sum(-1))
def rapidity(p):return .5*((p[...,3]+p[...,2]).clamp_min(0).add(MU).log()-(p[...,3]-p[...,2]).clamp_min(0).add(MU).log())
def cosine(p,q):
    den=torch.sqrt(p[...,:2].square().sum(-1)+MU**2)*torch.sqrt(q[...,:2].square().sum(-1)+MU**2)
    return ((p[...,:2]*q[...,:2]).sum(-1)/den).clamp(-1,1)
def distance(p,q):return (rapidity(p)-rapidity(q)).square()+2*(1-cosine(p,q))

def physical_health(p):
    m2=mass2(p);scale=p[...,3].square()+p[...,:3].square().sum(-1)+1
    healthy=torch.isfinite(p).all()&(p[...,3]>=0).all()&(m2>=-2e-6*scale).all()
    return healthy,(m2<0).sum()

def membership(a,valid):
    a=a.double().masked_fill(~valid[...,None],0)
    total=a.sum(-1,keepdim=True)
    denominator=torch.where(valid[...,None],total,torch.ones_like(total))
    healthy=torch.isfinite(a).all()&(a>=0).all()&((total.squeeze(-1)>0)|~valid).all()
    return a/denominator,healthy

class Physical(NamedTuple):
    assignment:torch.Tensor
    occupancy:torch.Tensor
    momenta:torch.Tensor
    gram:torch.Tensor
    rho:torch.Tensor
    effective:torch.Tensor
    content:torch.Tensor
    jet:torch.Tensor
    entropy:torch.Tensor
    healthy:torch.Tensor
    statistics:torch.Tensor

def reduce(a,hidden,vectors,valid):
    with scope('physical_views'),torch.autocast(hidden.device.type,enabled=False):
        a,healthy=membership(a,valid)
        p=vectors.double().masked_fill(~valid[...,None],0)
        h=hidden.double().masked_fill(~valid[...,None],0)
        n=a.sum(1);mom=torch.einsum('bns,bnd->bsd',a,p)
        gram=torch.einsum('bns,bnt->bst',a,a);rho=n/(n+.1)
        eff=n.square()/(gram.diagonal(dim1=-2,dim2=-1)+1e-8)
        content=torch.einsum('bns,bnd->bsd',a,h)/(n[...,None]+.1)
        jet=p.sum(1)
        safe=a.masked_fill(a==0,1)
        entropy=-(a*safe.log()).sum((1,2))/valid.sum(-1)/math.log(8)
        hp,negative=physical_health(p);hm,nm=physical_health(mom);hj,nj=physical_health(jet)
        residual=(mom.sum(1)-jet).abs();bound=1e-10*(1+p.abs().sum(1))
        healthy=healthy&hp&hm&hj&torch.isfinite(h).all()&(residual<=bound).all()
        healthy=healthy&torch.isfinite(content).all()&torch.isfinite(gram).all()&torch.isfinite(entropy).all()
        observe('physical',mom);observe('memberships',a)
        return Physical(a,n,mom,gram,rho,eff,content,jet,entropy,healthy,
            torch.stack((negative+nm+nj,(residual/bound).max())).double())

def locality(a,p,valid):
    with scope('locality'),torch.autocast(p.device.type,enabled=False):
        a,healthy=membership(a,valid);p=p.double().masked_fill(~valid[...,None],0)
        previous=torch.einsum('bns,bnd->bsd',a,p);jet=p.sum(1)
        radius=(pt(p)*distance(p,jet[:,None])).sum(-1)/(pt(p).sum(-1)+MU)
        radius=radius.clamp_min(.05**2)
        d=distance(p[:,:,None],previous[:,None])/(2*radius[:,None,None])
        d=d.masked_fill(~valid[...,None],0)
        healthy=healthy&torch.isfinite(d).all()
        observe('locality',d)
        return d,healthy

def slot_descriptor(physical):
    p=physical.momenta;e=p[...,3];m=mass(p)
    d=torch.stack((pt(p).log1p(),m.log1p(),e.log1p(),e/(physical.jet[:,None,3]+1),
        physical.occupancy.log1p(),physical.effective.log1p(),physical.rho,m/(e+1)),-1)
    return d

def composite(p,gram,u,v,jet):
    """Symmetric Phi over compact slot-set incidence matrices [M,8]."""
    with scope('composite_geometry'),torch.autocast(p.device.type,enabled=False):
        pu=torch.einsum('ms,bsd->bmd',u,p);pv=torch.einsum('ms,bsd->bmd',v,p)
        total=pu+pv;m=mass(total);mu=mass(pu);mv=mass(pv);e=total[...,3]
        guv=torch.einsum('mi,bij,mj->bm',u,gram,v)
        guu=torch.einsum('mi,bij,mj->bm',u,gram,u);gvv=torch.einsum('mi,bij,mj->bm',v,gram,v)
        overlap=guv/torch.sqrt((guu+1e-8)*(gvv+1e-8))
        d=torch.stack((pt(total).log1p(),m.log1p(),e.log1p(),e/(jet[:,None,3]+1),m/(e+1),
            (mu+mv)/(m+1),(mu-mv).abs()/(m+1),mu*mv/(m+1).square(),
            torch.minimum(pu[...,3],pv[...,3])/(e+1),(rapidity(pu)-rapidity(pv)).square().log1p(),
            1-cosine(pu,pv),overlap),-1)
        health=physical_health(pu)[0]&physical_health(pv)[0]&physical_health(total)[0]&torch.isfinite(d).all()
        observe('descriptors',d)
        return d,pu,pv,health
