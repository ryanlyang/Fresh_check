"""Masked mean-preserving Cayley action; no particle-square matrix in production."""
import torch
from .precision import scope

def j_left(x):
    r=x.shape[-2]//2
    return torch.cat((x[...,r:,:],-x[...,:r,:]),-2)

def action(q,k,v,valid,theta,*,mode='cayley',details=False):
    if (q.shape!=k.shape or q.ndim!=4 or q.shape[:3]!=v.shape[:3]
            or valid.shape!=(q.shape[0],q.shape[2]) or valid.dtype!=torch.bool
            or theta.shape!=(q.shape[1],) or not bool(valid.any(-1).all())):
        raise ValueError('Cayley shape/valid-count/strength contract')
    dtype=torch.float64 if q.dtype==torch.float64 else torch.float32
    m=valid[:,None,:,None]
    with torch.autocast(q.device.type,enabled=False),scope('cayley.core'),torch.profiler.record_function('cayley.core'):
        q0=torch.where(m,q.to(dtype),0);k0=torch.where(m,k.to(dtype),0);value=torch.where(m,v.to(dtype),0)
        if not all(bool(x.isfinite().all()) for x in (q0,k0,value,theta)):
            raise FloatingPointError('Nonfinite valid projected Cayley input')
        count=valid.sum(-1).to(dtype)[:,None,None,None]
        with torch.profiler.record_function('cayley.center'):
            qt=q0.tanh();kt=k0.tanh()
            # x-mean(x) == (x-a)-mean(x-a). A valid-particle anchor avoids
            # subtracting two large nearly equal means while remaining FP32.
            # Mask the differences before the reduction, including hole masks.
            first=valid.to(torch.int64).argmax(-1)[:,None,None,None]
            index=first.expand(-1,q.shape[1],1,q.shape[-1])
            qd=torch.where(m,qt-qt.gather(-2,index),0)
            kd=torch.where(m,kt-kt.gather(-2,index),0)
            qc=torch.where(m,qd-qd.sum(-2,keepdim=True)/count,0)
            kc=torch.where(m,kd-kd.sum(-2,keepdim=True)/count,0)
            factors=torch.cat((qc,kc),-1)/count.sqrt()
        with torch.profiler.record_function('cayley.normalization'):
            gram0=factors.transpose(-1,-2)@factors;h0=gram0@gram0
            bound=(h0.square().sum((-1,-2),keepdim=True)+1e-8).pow(1/8)
            u=factors/bound;alpha=1.5*theta.to(dtype).sigmoid()[None,:,None,None]
            gram=u.transpose(-1,-2)@u
        size=gram.shape[-1];eye=torch.eye(size,device=q.device,dtype=dtype)
        if mode=='damped':
            mean=value.sum(-2,keepdim=True)/count;source=torch.where(m,value-mean,0);a=1.1;beta=9/11
        else:mean=None;source=value;a=1.;beta=1.
        rhs=j_left(u.transpose(-1,-2)@source)
        if mode in ('cayley','damped'):
            system=eye-alpha/(2*a)*j_left(gram)
            with scope('cayley.solve'),torch.profiler.record_function('cayley.solve'):
                solution=torch.linalg.solve(system,rhs)
            y=(mean+beta*source if mode=='damped' else value)+alpha/(a*a)*(u@solution)
        elif mode=='signed':
            system=eye.expand_as(gram);solution=rhs;y=value+alpha*(u@rhs)
        else:raise ValueError('Unknown transport control')
        y=torch.where(m,y,0)
        if not bool(y.isfinite().all()):raise FloatingPointError('Nonfinite Cayley solve/action')
        with scope('cayley.boundary'):
            returned=y.to(v.dtype)
            if not bool(returned.isfinite().all()):raise FloatingPointError('Nonfinite Cayley boundary cast')
    if not details:return returned
    return returned,dict(q=q,k=k,v=v,valid=valid,theta=theta,F=factors,b=bound,U=u,alpha=alpha,
        G=gram,M=system,R=rhs,Z=solution,Y=y,returned=returned)

def CayleyCore(q0,k0,v,valid,theta):
    if q0.ndim!=4 or q0.shape[1]!=2 or q0.shape[-1]!=8 or v.shape[-1]!=16:raise ValueError('Frozen two rank-eight heads')
    return action(q0,k0,v,valid,theta)
