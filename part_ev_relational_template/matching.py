"""Exactly eight proximal outer updates, each exactly 32 attached log sweeps."""
from dataclasses import dataclass
from contextlib import nullcontext
import torch
from torch.utils.checkpoint import checkpoint
from .config import POLICY
from .objective import relation_terms,objective,generalized_kl
from .observations import typed,recomputation

@dataclass
class PlanResult:
    plan: torch.Tensor
    log_plan: torch.Tensor
    row_error: torch.Tensor
    target_error: torch.Tensor
    healthy: torch.Tensor
    history: tuple
    boundaries: tuple=()

def direction(value):
    scale=value.abs().amax(-1,keepdim=True).clamp_min(1.)
    scaled=value/scale
    return scaled/(scaled.square().sum(-1,keepdim=True)+(1e-4/scale).square()).sqrt()

def _outer(logp,cost,a,b,valid,dense,squares,powers,beta,nu,initial):
    with torch.autocast(cost.device.type,enabled=False),torch.profiler.record_function('relational.outer'):
        mask=valid[:,None,:,None]
        p=torch.where(mask,initial if initial.numel() else logp.exp(),0.)
        rel=relation_terms(p,(dense,squares,powers),beta,nu,a,valid)
        g=cost+rel.gradient.to(cost.dtype)
        la=torch.where(valid,a,1.).log()[:,None,:];lb=b.log()
        kernel=(torch.where(mask,logp,0.)+.25*(la[...,None]+lb[:,:,None,:])-g)/1.25
        typed('solver',kernel)
        v=torch.zeros_like(b)
        with torch.profiler.record_function('relational.sweeps'):
            for _ in range(32):
                u=la-torch.logsumexp(kernel+v[:,:,None,:],-1)
                masked_u=torch.where(valid[:,None,:],u,-torch.inf)
                v=lb-torch.logsumexp(kernel+masked_u[...,None],-2)
                gauge=(b*v).sum(-1,keepdim=True)
                v=v-gauge;u=u+gauge
        lp=torch.where(mask,kernel+u[...,None]+v[:,:,None,:],-torch.inf)
        result=torch.where(mask,lp.exp(),0.)
        rows=result.sum(-1);columns=result.sum(-2)
        row=torch.where(valid[:,None,:],(rows-a[:,None,:]).abs()/torch.where(valid,a,1.)[:,None,:],0.).amax(-1)
        col=((columns-b).abs()/b).amax(-1)
        health=(torch.isfinite(torch.where(mask,lp,0.)).all((-1,-2))&torch.isfinite(result).all((-1,-2))
            &torch.where(mask,result>0,True).all((-1,-2))&(row<=1e-3)&(col<=2e-5)
            &((a.sum(-1)-1).abs()<=2e-5)[:,None]&((b.sum(-1)-1).abs()<=2e-5))
        # Diagnostics remain attached outputs of a pure region, never mutations.
        before=objective(p,logp,cost,a,b,valid,rel)
        ab=a.double()[:,None,:,None]*b.double()[:,:,None,:]
        logab=torch.where(valid,a,1.).double().log()[:,None,:,None]+b.double().log()[:,:,None,:]
        surrogate=(result.double()*g.double()).sum((-1,-2))+.25*generalized_kl(result,lp,ab,logab,valid)+generalized_kl(result,lp,p,logp,valid)
        displacement=(result.double()-p.double()).abs().sum((-1,-2))
        return lp,row,col,health,before,surrogate,displacement

def match(cost,a,b,valid,relations,beta,nu,*,checkpointed=True,capture=False):
    if (cost.ndim!=4 or cost.dtype not in (torch.float32,torch.float64) or a.shape!=valid.shape
            or valid.dtype!=torch.bool or not bool(valid.any(-1).all()) or b.shape!=cost.shape[:2]+cost.shape[-1:]):
        raise ValueError('Aligned positive transport inputs required')
    if not bool((torch.where(valid,a>0,a==0)).all()&(b>0).all()&torch.isfinite(cost).all()):
        raise FloatingPointError('Invalid source/target/node inputs')
    with torch.autocast(cost.device.type,enabled=False):
        lp=torch.where(valid[:,None,:,None],torch.where(valid,a,1.).log()[:,None,:,None]+b.log()[:,:,None,:],-torch.inf)
        if capture and (cost.shape[0]>4 or cost.shape[2]>17):raise ValueError('Only bounded fixture boundary capture is allowed')
        history=[];boundaries=[];healthy=torch.ones_like(b[...,0],dtype=torch.bool)
        for index in range(8):
            initial=a[:,None,:,None]*b[:,:,None,:] if index==0 else a.new_empty(0)
            args=(lp,cost,a,b,valid,*relations,beta,nu,initial)
            if checkpointed and torch.is_grad_enabled() and any(t.requires_grad for t in args):
                values=checkpoint(_outer,*args,use_reentrant=False,preserve_rng_state=False,
                    context_fn=lambda:(nullcontext(),recomputation()))
            else:values=_outer(*args)
            lp,row,col,health,*diagnostic=values
            healthy=healthy&health
            history.append((row,col,*diagnostic))
            if capture:boundaries.append(lp.exp())
        return PlanResult(lp.exp(),lp,row,col,healthy,tuple(history),tuple(boundaries))
