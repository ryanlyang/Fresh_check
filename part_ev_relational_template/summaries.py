"""Attached conditional statistics and complete finite-mass retrieval contrast."""
import math
import torch
from .objective import relation_terms,generalized_kl
from .observations import typed

def assemble_features(x,atoms,a,b,bhat,delta,valid,cost,p,logp,relations,beta,nu):
    with torch.autocast(x.device.type,enabled=False):
        x=x.double();atoms=atoms.double();a=a.double();b=b.double();bhat=bhat.double();delta=delta.double()
        cost=cost.double();p=p.double();logp=logp.double()
        loga=torch.where(valid,a,1.).log()[:,None,:,None]
        logb=b.log()[:,:,None,:];mask=valid[:,None,:,None]
        scores=torch.where(mask,loga-cost/.25,-torch.inf)
        logz=torch.logsumexp(scores,-2)
        logq=logb+scores-logz[:,:,None,:];q=logq.exp()
        fcol=-.25*(b*logz).sum(-1)+.25*(a.sum(-1)[:,None]*b.sum(-1)-b.sum(-1))
        comp=.25*generalized_kl(p,logp,q,logq,valid)
        kl=.25*generalized_kl(p,logp,a[:,None,:,None]*b[:,:,None,:],loga+logb,valid)
        relation=relation_terms(p,relations,beta,nu,a,valid)
        reference=relation_terms(q,relations,beta,nu,a,valid)
        v=p.sum(-2);cond=p[...,1:]/v[:,:,None,1:]
        bary=torch.einsum('bcnk,bnd->bckd',cond,x)
        unary=(cond*cost[...,1:]).sum(-2)
        effective=cond.square().sum(-2).reciprocal()
        logcond=torch.where(mask,cond,1.).log()
        entropy=-(cond*logcond).sum(-2)
        count=valid.sum(-1).double()
        mismatch=torch.stack([(p*w).sum(-2)/(relation.support+v/16) for w in relation.w],-1)
        coverage=(cond*((.5-cost[...,1:])/.1).sigmoid()).sum(-2)
        features=torch.cat((bary-atoms[None],unary[...,None],effective.log1p()[...,None]/math.log(129),
            entropy[...,None]/count.clamp_min(2).log()[:,None,None,None],
            bhat[None,:,:,None].expand(len(p),-1,-1,-1),mismatch[:,:,1:],
            (relation.support[...,1:]/v[...,1:])[...,None],coverage[...,None]),-1)
        total=(p*cost).sum((-1,-2));r=p[...,1:].sum(-1)
        scalars=torch.stack((total,relation.energy,kl,fcol,comp,relation.energy-reference.energy,
            delta[:,None].expand_as(total),(count.log1p()/math.log(129))[:,None].expand_as(total),
            ((relation.h-1/16)/relation.h)[:,None].expand_as(total),(coverage*bhat[None]).sum(-1),
            (p[...,1:]*cost[...,1:]).sum((-1,-2))/(1-delta[:,None]),
            (r.sum(-1).square()-r.square().sum(-1))/relation.h[:,None]),-1)
        # Actual descriptor ranges, rather than exact-unit rounded assumptions.
        dense,_,powers=relations
        relation_min=torch.minimum(dense.amin(),torch.zeros((),device=p.device,dtype=p.dtype))
        relation_max=torch.maximum(dense.amax(),torch.ones((),device=p.device,dtype=p.dtype))
        tracking=relations[2][:,:,1]
        relation_max=torch.maximum(relation_max,((tracking.amax(-1)-tracking.amin(-1)).square()/4).amax())
        lmax=torch.maximum(relation_min.square(),(relation_max-1).square()).maximum(relation_max.square()).maximum((relation_min-1).square())
        u=p.sum(-1);distinct=u.sum(-1).square()-u.square().sum(-1)
        numerators=torch.stack([(p*w).sum(-2) for w in relation.w],-1)
        healthy=(torch.isfinite(features).all((-1,-2))&torch.isfinite(scalars).all(-1)
            &(relation.energy>=-1e-10)&(relation.energy<=lmax*distinct/relation.h[:,None]+1e-10)
            &(numerators>=-1e-10).all((-1,-2))&(numerators<=lmax*relation.support[...,None]+1e-10).all((-1,-2))
            &(comp>=-1e-10)&(entropy>=-1e-10).all(-1))
        typed('summaries',features);typed('objectives',scalars)
        return features,scalars,healthy
