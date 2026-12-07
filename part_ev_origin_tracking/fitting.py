"""Finite differentiable robust fit and exact deletion of its FINAL tangent.

No dense inverse, nonlinear-LOO claim, detached solver or per-jet state cache.
"""
from dataclasses import replace
import torch
from torch.utils.checkpoint import checkpoint
from .config import SCIENCE as C, POLICY
from .geometry import residual,robust,position
from .observations import typed,record


def bounded_step(delta):
    return C['step_bound']*delta/(C['step_bound']**2+delta.square().sum(-1,keepdim=True)).sqrt()


def solve(matrix,rhs):
    matrix=(matrix+matrix.transpose(-1,-2))/2
    chol,info=torch.linalg.cholesky_ex(matrix)
    if not bool((info==0).all()):raise FloatingPointError('Non-SPD tracking tangent; no fallback')
    value=torch.cholesky_solve(rhs[...,None],chol).squeeze(-1)
    error=torch.linalg.vector_norm((matrix@value[...,None]).squeeze(-1)-rhs,dim=-1)
    scale=torch.linalg.matrix_norm(matrix)*torch.linalg.vector_norm(value,dim=-1)+torch.linalg.vector_norm(rhs,dim=-1)+1e-30
    relative=error/scale
    if not bool(torch.isfinite(value).all() and (relative<=POLICY['solve_residual']).all()):
        raise FloatingPointError('Tracking solve residual exceeded')
    typed('solves',value);record({'solve_relative_residual':relative})
    return value


def tangent(w,a,m):
    r,j=residual(w,m);rho,omega=robust(r)
    q=m.usable[:,None].to(r.dtype)
    z=1+(a[...,None]*q).sum((-1,-2))
    weight=a[...,None]*q*omega/z[...,None,None]
    g=torch.einsum('bknc,bkncd,bknce->bkde',weight,j,j)
    b=C['position_prior']*w+torch.einsum('bknc,bkncd,bknc->bkd',weight,j,r)
    trace=g.diagonal(dim1=-2,dim2=-1).sum(-1)
    eta=C['damping_floor']+C['damping_trace']*trace/3
    eye=torch.eye(3,dtype=w.dtype,device=w.device)
    matrix=g+(C['position_prior']+eta)[...,None,None]*eye
    return dict(r=r,j=j,rho=rho,omega=omega,z=z,weight=weight,g=g,b=b,matrix=matrix)


def assignment(logits,cost,m):
    priors=logits.new_tensor(C['priors']).log()
    a=(logits+priors-.5*cost).softmax(-1)
    unassigned=torch.zeros_like(a);unassigned[...,-1]=1
    a=torch.where(m.eligible[...,None],a,unassigned)
    return torch.where(m.valid[...,None],a,torch.zeros_like(a))


def costs(w,m):
    r,_=residual(w,m);rho,_=robust(r)
    denom=m.usable.sum(-1).clamp_min(1)[:,None]
    origins=(rho.sum(-1)/denom).transpose(1,2)
    prompt_r,_=residual(torch.zeros_like(w[:,:1]),m)
    prompt=robust(prompt_r)[0].sum(-1).transpose(1,2)/denom.transpose(1,2)
    return torch.cat((20*(origins/20).tanh(),20*(prompt/20).tanh(),torch.full_like(prompt,2.)),dim=-1)


def fit(logits,m):
    logits=logits.double();a=assignment(logits,torch.zeros_like(logits),m)
    w=logits.new_zeros(logits.shape[0],4,3)
    for round_index in range(3):
        weights=a[...,:4].transpose(1,2)
        for _ in range(3):
            with torch.profiler.record_function('origin.fit'):
                t=tangent(w,weights,m)
                w=w+bounded_step(solve(t['matrix'],-t['b']))
        if round_index<2:
            with torch.profiler.record_function('origin.memberships'):
                a=assignment(logits,costs(w,m),m)
    typed('fits',w)
    return w,a


def support(w,a,m,t):
    weights=a[...,:4].transpose(1,2)*m.eligible[:,None]
    mass=weights.sum(-1);neff=mass.square()/(weights.square().sum(-1)+1e-12)
    g=t['g'];trace=g.diagonal(dim1=-2,dim2=-1).sum(-1)
    gamma=27*torch.linalg.det(g)/(trace.pow(3)+1e-18)
    if not bool(torch.isfinite(gamma).all() and (gamma>=-1e-10).all() and (gamma<=1+1e-10).all()):
        raise FloatingPointError('Tracking condition determinant out of range')
    gamma=gamma.clamp(0,1)
    gate=(mass.square()/(mass.square()+4)*(neff-2).relu()/(neff+2)
          *gamma/(gamma+.001)*trace/(trace+.003))
    typed('support',gate);record(dict(slot_mass=mass,effective_support=neff,conditioning=gamma,gate=gate))
    return mass,neff,gamma,gate


def deleted(w,a,m,t,*,tile=32,checkpointed=True):
    """a [B,4,N]; delete BOTH coordinates with final Z/omega/J/eta held local.

    Gradients still flow through their entire finite-program provenance. Tiled
    reconstruction bounds live [B,4,T,3,3] solve buffers; no N-by-N object.
    """
    results=[]
    for start in range(0,a.shape[-1],tile):
        stop=min(start+tile,a.shape[-1])
        mm=replace(m,**{key:getattr(m,key)[:,start:stop] for key in
            ('u','normal','cot','curvature','observed','scale','usable','eligible','valid')})
        def segment(ww,weight,j,r,matrix,b,mm=mm):
            with torch.profiler.record_function('origin.deleted'):
                gi=torch.einsum('bknc,bkncd,bknce->bknde',weight,j,j)
                bi=torch.einsum('bknc,bkncd,bknc->bknd',weight,j,r)
                delta=solve(matrix[:,:,None]-gi,-(b[:,:,None]-bi))
                minus=ww[:,:,None]+bounded_step(delta)
                rr,_=residual(minus,mm,rows=True)
                return rr
        args=(w,t['weight'][:,:,start:stop],t['j'][:,:,start:stop],t['r'][:,:,start:stop],t['matrix'],t['b'])
        rr=checkpoint(segment,*args,use_reentrant=False) if checkpointed and torch.is_grad_enabled() else segment(*args)
        results.append(rr)
    return typed('deleted',torch.cat(results,dim=2))
