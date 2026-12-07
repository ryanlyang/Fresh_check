"""Finite differentiable transport. No detached solves, repairs or warm starts."""
from dataclasses import dataclass
import math
import torch
from torch.utils.checkpoint import checkpoint
from .config import SCIENCE, POLICY
from .observations import typed


@dataclass
class PlanResult:
    plan: torch.Tensor
    log_plan: torch.Tensor
    row_error: torch.Tensor
    target_error: torch.Tensor
    healthy: torch.Tensor


@dataclass
class ReferenceResult:
    plan: torch.Tensor
    log_plan: torch.Tensor
    objective: torch.Tensor
    log_z: torch.Tensor


def direction(value):
    """Attached overflow-safe implementation of v/sqrt(v.v+1e-8)."""
    scale=value.abs().amax(-1,keepdim=True).clamp_min(1.)
    scaled=value/scale
    return scaled/(scaled.square().sum(-1,keepdim=True)+(1e-4/scale).square()).sqrt()


def _segment(kernel, log_a, log_b, b, v, valid, sweeps):
    for _ in range(sweeps):
        with torch.profiler.record_function('template.solver.row'):
            u=log_a[:,None,:]-torch.logsumexp(kernel+v[:,:,None,:],dim=-1)
            u=torch.where(valid[:,None,:],u,-torch.inf)
        with torch.profiler.record_function('template.solver.column'):
            v=log_b-torch.logsumexp(kernel+u[:,:,:,None],dim=-2)
            gauge=(b*v).sum(-1,keepdim=True)
            v=v-gauge
            u=u+gauge
    return u,v


def match(cost, source, target, valid, *, checkpointed=True):
    if (cost.ndim!=4 or source.shape!=valid.shape or source.shape!=(cost.shape[0],cost.shape[2])
            or target.shape!=(cost.shape[0],cost.shape[1],cost.shape[3])
            or valid.dtype!=torch.bool or not bool(valid.any(-1).all())):
        raise ValueError('Aligned nonempty [B,C,N,K] transport required')
    if cost.dtype not in (torch.float32,torch.float64):
        raise ValueError('Transport must run in FP32 or explicit FP64 oracle mode')
    kernel=-cost/SCIENCE['entropy']
    log_a=torch.where(valid,source,1.).log()
    log_b=target.log()
    v=torch.zeros_like(target)
    u=None
    for _ in range(SCIENCE['sweeps']//SCIENCE['segment']):
        args=(kernel,log_a,log_b,target,v,valid,SCIENCE['segment'])
        if checkpointed and torch.is_grad_enabled() and any(x.requires_grad for x in args if isinstance(x,torch.Tensor)):
            u,v=checkpoint(_segment,*args,use_reentrant=False,preserve_rng_state=False)
        else:
            u,v=_segment(*args)
    log_p=kernel+u[:,:,:,None]+v[:,:,None,:]
    p=log_p.exp()
    rows=p.sum(-1)
    row_error=torch.where(valid[:,None,:],(rows-source[:,None,:]).abs()/source[:,None,:].clamp_min(1e-30),0.).amax(-1)
    column_error=((p.sum(-2)-target).abs()/target).amax(-1)
    healthy=(torch.isfinite(cost).all((-1,-2))&torch.isfinite(p).all((-1,-2))
        &torch.isfinite(torch.where(valid[:,None,:,None],log_p,0.)).all((-1,-2))
        &(row_error<=POLICY['row_residual'])&(column_error<=POLICY['target_residual'])
        &((source>0)|~valid).all(-1)[:,None]&(target>0).all(-1)
        &((source.sum(-1)-1).abs()<=POLICY['bound_slack'])[:,None]
        &((target.sum(-1)-1).abs()<=POLICY['bound_slack'])
        &(torch.where(valid,source,0.)==source).all(-1)[:,None]
        &(cost.amin((-1,-2))>=-POLICY['bound_slack'])
        &(cost.amax((-1,-2))<=2+POLICY['bound_slack']))
    typed('solver',p)
    return PlanResult(p,log_p,row_error,column_error,healthy)


def independent_reference(cost, source, target, valid):
    log_a=torch.where(valid,source,1.).log()
    scores=log_a[:,None,:,None]-cost/SCIENCE['entropy']
    scores=torch.where(valid[:,None,:,None],scores,-torch.inf)
    log_z=torch.logsumexp(scores,-2)
    log_q=target.log()[:,:,None,:]+scores-log_z[:,:,None,:]
    q=log_q.exp()
    objective=-SCIENCE['entropy']*(target*log_z).sum(-1)
    typed('independent',q)
    return ReferenceResult(q,log_q,objective,log_z)


def summarize(x, atoms, source, target, proportions, delta, valid, cost, result, reference):
    """Allocation summaries; every normalization derivative stays attached."""
    p=result.plan
    log_p=torch.where(valid[:,None,:,None],result.log_plan,0.)
    log_a=torch.where(valid,source,1.).log()[:,None,:,None]
    log_b=target.log()[:,:,None,:]
    total=(p*cost).sum((-1,-2))
    objective=total+SCIENCE['entropy']*(p*(log_p-log_a-log_b)).sum((-1,-2))
    gap=objective-reference.objective
    conditional=p[:,:,:,1:]/p[:,:,:,1:].sum(-2,keepdim=True)
    barycentre=torch.einsum('bcnk,bnd->bckd',conditional,x)
    energy=(conditional*cost[:,:,:,1:]).sum(-2)
    effective=conditional.square().sum(-2).reciprocal()
    log_cond=torch.where(valid[:,None,:,None],log_p[:,:,:,1:]-p[:,:,:,1:].sum(-2,keepdim=True).log(),0.)
    entropy=-(conditional*log_cond).sum(-2)
    count=valid.sum(-1).to(x.dtype)
    atom_features=torch.cat((barycentre-atoms[None],energy[...,None],
        effective.log1p()[...,None]/math.log(129),
        entropy[...,None]/count.clamp_min(2).log()[:,None,None,None],
        proportions[None,:,:,None].expand(len(x),-1,-1,-1)),-1)
    foreground=(p[:,:,:,1:]*cost[:,:,:,1:]).sum((-1,-2))/(1-delta[:,None])
    scalars=torch.stack((total,reference.objective,gap,foreground,
        delta[:,None].expand_as(gap),(count.log1p()/math.log(129))[:,None].expand_as(gap)),-1)
    healthy=(result.healthy&torch.isfinite(atom_features).all((-1,-2))
        &torch.isfinite(scalars).all(-1)&(gap>=-POLICY['bound_slack'])
        &(entropy.amin(-1)>=-POLICY['bound_slack']))
    typed('summaries',atom_features)
    return atom_features,scalars,healthy
