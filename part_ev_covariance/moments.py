"""Mask-safe, anchored, weighted full contextual covariance; no raw-moment cancellation."""
import torch
from .config import SCIENCE as C,POLICY
from .observations import typed


def finite(value,name):
    good=torch.isfinite(value)
    if not bool(good.all()):
        where=(~good).nonzero();first=where[0].detach().cpu().tolist()
        raise FloatingPointError(f'Nonfinite covariance {name}: first_index={first}, count={len(where)}')
    return value


def compute(x,raw_score,valid):
    if (x.ndim!=3 or x.shape[-1]!=32 or not 1<=x.shape[1]<=128 or x.shape[0]<1
            or raw_score.shape!=x.shape[:2] or valid.shape!=x.shape[:2] or valid.dtype!=torch.bool
            or not bool(valid.any(-1).all())):
        raise ValueError('Expected nonempty aligned B,N<=128,32 covariance view/masses')
    xx=finite(torch.where(valid[...,None],x.double(),torch.zeros_like(x,dtype=torch.float64)),'valid projected view')
    score=finite(torch.where(valid,raw_score.double(),torch.zeros_like(raw_score,dtype=torch.float64)),
                 'valid score preactivation')
    if bool((xx.abs()>1).any()):raise ValueError('Covariance view outside bounded tanh domain')
    n=valid.sum(-1).double();s=C['score_bound']*torch.tanh(score)
    logits=torch.where(valid,s,torch.full_like(s,-torch.inf))
    q=torch.softmax(logits,dim=-1)
    u=torch.where(valid,C['uniform_fraction']/n[:,None]+(1-C['uniform_fraction'])*q,torch.zeros_like(q))
    pi=u/u.sum(-1,keepdim=True)
    mass_error=(pi.sum(-1)-1).abs()
    floor_slack=torch.where(valid,pi-.5/n[:,None],torch.zeros_like(pi)).min(-1).values
    neff=1/pi.square().sum(-1)
    if (bool((mass_error>POLICY['mass_atol']).any())
            or bool((floor_slack< -POLICY['support_atol']).any())
            or bool(((neff<1-POLICY['support_atol'])|(neff>n+POLICY['support_atol'])).any())):
        raise FloatingPointError('Covariance normalization/floor/effective-support bound')
    anchor=xx.sum(1)/n[:,None]
    mu=anchor+(pi[...,None]*torch.where(valid[...,None],xx-anchor[:,None],torch.zeros_like(xx))).sum(1)
    centered=torch.where(valid[...,None],xx-mu[:,None],torch.zeros_like(xx))
    # Never differentiate sqrt(0) on padding, even when multiplying it by zero.
    safe_mass=torch.where(valid,pi,torch.ones_like(pi))
    weighted_rows=torch.where(valid[...,None],safe_mass.sqrt()[...,None]*centered,torch.zeros_like(centered))
    with torch.profiler.record_function('covariance.centering_gram'):
        gram=weighted_rows.transpose(-1,-2)@weighted_rows
        skew=torch.linalg.matrix_norm(gram-gram.transpose(-1,-2))/torch.linalg.matrix_norm(gram).clamp_min(1)
        covariance=(gram+gram.transpose(-1,-2))*.5
    trace=covariance.diagonal(dim1=-2,dim2=-1).sum(-1)
    diagonal=covariance.diagonal(dim1=-2,dim2=-1)
    slack=POLICY['diagonal_atol']*trace.clamp_min(1)
    if (bool((skew>POLICY['skew_atol']).any()) or bool((trace<0).any())
            or bool((trace>32+POLICY['trace_atol']).any()) or bool((diagonal< -slack[:,None]).any())):
        raise FloatingPointError('Covariance Gram skew/diagonal/trace bound')
    variance_scale=(diagonal.clamp_min(0)+C['absolute_floor']).sqrt()-C['absolute_floor']**.5
    for name,value in (('masses',pi),('mean',mu),('covariance',covariance),('marginal scale',variance_scale)):
        finite(value,name)
    typed('moments',covariance);typed('masses',pi)
    return dict(x=xx,score=s,pi=pi,q=q,n=n,neff=neff,mu=mu,covariance=covariance,trace=trace,
                variance_scale=variance_scale,mass_error=mass_error,floor_slack=floor_slack,
                skew=skew,diagonal_repairs=(diagonal<0).sum(-1))
