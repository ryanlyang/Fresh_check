"""Analytic differentiable finite energy refinement; no nested autograd in production."""
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .precision import scope,PHASE
from .observations import ACTIVE

EPS=1e-5
def rms(x):
    denominator=(x.square().mean(-1,keepdim=True)+EPS).sqrt()
    return x/denominator,denominator

def jacobian(normalized,denominator,value):
    return (value-normalized*(normalized*value).mean(-1,keepdim=True))/denominator

def force(x,anchor,bias,valid,P,T,t_raw,q_raw,*,mode='reciprocal',scale=1.,details=False):
    if (x.ndim!=3 or anchor.shape!=x.shape or valid.shape!=x.shape[:2] or valid.dtype!=torch.bool
            or bias.shape!=(len(x),P.shape[0],x.shape[1],x.shape[1]) or P.shape[-1]!=x.shape[-1]
            or T.shape[-1]!=x.shape[-1] or not bool(valid.any(-1).all())):raise ValueError('Refinement shape/count contract')
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    with torch.autocast(x.device.type,enabled=False),scope('refinement.statistics'):
        x=torch.where(valid[...,None],x.to(dtype),0);anchor=torch.where(valid[...,None],anchor.to(dtype),0)
        pair=valid[:,None,:,None]&valid[:,None,None,:]
        active=pair&~torch.eye(x.shape[1],device=x.device,dtype=torch.bool)[None,None]
        b=torch.where(active,bias.to(dtype),0)
        if not all(bool(v.isfinite().all()) for v in (x,anchor,b,P,T,t_raw,q_raw)):raise FloatingPointError('Nonfinite valid refinement input/parameter')
        d=x.shape[-1];h,p=P.shape[:2];beta=p**-.5;beta_d=d**-.5
        directions,ds=rms(T.to(dtype))
    with scope('refinement.projection'),torch.profiler.record_function('refinement.projection'):
        projected=F.linear(x,P.reshape(h*p,d))
    with torch.autocast(x.device.type,enabled=False),scope('refinement.statistics'),torch.profiler.record_function('refinement.separation'):
        z=projected.to(dtype).reshape(len(x),x.shape[1],h,p).transpose(1,2)
        u,zs=rms(z)
        scores=beta*(u@u.transpose(-1,-2))+b
        scores=scores.masked_fill(~active,-torch.inf)
        logits=torch.cat((scores,scores.new_zeros((*scores.shape[:-1],1))),-1)
        probabilities=logits.softmax(-1);a=probabilities[...,:-1]
        lse=torch.logsumexp(logits,-1)
        receiver=.5*(a@u);sender=.5*(a.transpose(-1,-2)@u)
        v=receiver+sender if mode!='one_sided' else scale*2*receiver
        vjp=jacobian(u,zs,v).transpose(1,2).reshape(len(x),x.shape[1],h*p)
    with scope('refinement.return'),torch.profiler.record_function('refinement.return'):
        separating=F.linear(vjp,P.reshape(h*p,d).T)
    with torch.autocast(x.device.type,enabled=False),scope('refinement.statistics'):
        separating=separating.to(dtype);y,ys=rms(x)
    with scope('refinement.direction_analysis'),torch.profiler.record_function('refinement.direction_analysis'):
        raw_direction=F.linear(y,directions)
    with torch.autocast(x.device.type,enabled=False),scope('refinement.statistics'),torch.profiler.record_function('refinement.attraction'):
        direction_logits=raw_direction.to(dtype)*beta_d;pi=direction_logits.softmax(-1)
        centered=pi-1/T.shape[0]
    with scope('refinement.direction_return'),torch.profiler.record_function('refinement.direction_return'):
        direction_return=F.linear(centered,directions.T)
    with torch.autocast(x.device.type,enabled=False),scope('refinement.statistics'):
        attraction=-jacobian(y,ys,direction_return.to(dtype))
        eta=.5*t_raw.to(dtype).sigmoid();kappa=.05+.95*q_raw.to(dtype).sigmoid()
        if mode=='unanchored':kappa=kappa*0
        anchoring=kappa*(x-anchor)
        total=torch.where(valid[...,None],separating+attraction+anchoring,0)
        if not bool(total.isfinite().all()):raise FloatingPointError('Nonfinite analytic force')
        if not details:return total
        energy_pair=lse.sum((1,2))/(2*beta)
        # mean(logits) == beta_d * mean(D).y in real arithmetic, and keeps
        # centering on the same rounded learned analysis during AMP.
        per_direction=-(torch.logsumexp(direction_logits,-1)-math.log(T.shape[0])-direction_logits.mean(-1))/beta_d
        energy_direction=torch.where(valid,per_direction,0).sum(-1)
        energy_anchor=.5*kappa*(x-anchor).square().sum((1,2))
        return total,dict(projection_dtype=str(projected.dtype),direction_dtype=str(raw_direction.dtype),force=total,separating=torch.where(valid[...,None],separating,0),direction=torch.where(valid[...,None],attraction,0),
            anchoring=anchoring,receiver=receiver,sender=sender,eta=eta,kappa=kappa,
            energy=energy_pair+energy_direction+energy_anchor,
            rms_state_min=ys.masked_select(valid[...,None]).min(),
            rms_projection_min=zs.masked_select(valid[:,None,:,None]).min(),rms_direction_min=ds.min(),
            null_mass=probabilities[...,-1],row_mass=a.sum(-1),column_mass=a.sum(-2),
            pair_entropy=-(probabilities*probabilities.clamp_min(1e-30).log()).sum(-1),
            direction_entropy=-(pi*pi.clamp_min(1e-30).log()).sum(-1))

def two_steps(x,anchor,bias,valid,P,T,t_raw,q_raw,*,mode='reciprocal',scale=1.,details=False,steps=2):
    records=[]
    for step in range(steps):
        with torch.profiler.record_function('refinement.force'):
            result=force(x,anchor,bias,valid,P,T,t_raw,q_raw,mode=mode,scale=scale,details=details)
        g,info=result if details else (result,None)
        with torch.autocast(x.device.type,enabled=False),scope('refinement.update'):
            eta=.5*t_raw.sigmoid();new=torch.where(valid[...,None],x-eta*g,0)
            if not bool(new.isfinite().all()):raise FloatingPointError('Nonfinite finite-step update')
        if details:records.append(dict(input=x,output=new,force=g,diagnostics=info))
        x=new
    return (x,records) if details else x

def initialization_seed(seed,index,name):
    value=hashlib.sha256(f'reciprocal-refinement-v1:{seed}:{index}:{name}'.encode()).digest()
    return int.from_bytes(value[:8],'little')%2**63

class RefinementMacro(nn.Module):
    def __init__(self,index,*,seed=101,checkpointed=True,mode='reciprocal',scale=1.,steps=2):
        super().__init__();self.index=index;self.checkpointed=checkpointed;self.mode=mode;self.scale=scale;self.steps=steps
        p=torch.empty(128,128)
        nn.init.orthogonal_(p,generator=torch.Generator().manual_seed(initialization_seed(seed,index,'P')))
        self.P=nn.Parameter(p.reshape(8,16,128))
        self.T=nn.Parameter(torch.randn(512,128,generator=torch.Generator().manual_seed(initialization_seed(seed,index,'T'))))
        self.t_raw=nn.Parameter(torch.zeros(()));self.q_raw=nn.Parameter(torch.tensor(math.log(4/15),dtype=torch.float64).float())
    def pure(self,x,anchor,bias,valid,details):
        from contextlib import nullcontext
        with torch.profiler.record_function('refinement.recompute') if PHASE.get()=='backward' else nullcontext():
            return two_steps(x,anchor,bias,valid,self.P,self.T,self.t_raw,self.q_raw,mode=self.mode,scale=self.scale,details=details,steps=self.steps)
    def forward(self,x,anchor,bias,valid):
        observe=ACTIVE.get() is not None
        # Snapshot parameters BEFORE the forward/optimizer. No learned term in
        # the force graph is detached; these copies are diagnostics only.
        before={k:getattr(self,k).detach().cpu().clone() for k in ('P','T','t_raw','q_raw')} if observe else None
        if self.training and self.checkpointed and torch.is_grad_enabled():
            with torch.profiler.record_function('refinement.checkpoint'):
                result=checkpoint(self.pure,x,anchor,bias,valid,observe,use_reentrant=False,preserve_rng_state=False)
        else:result=self.pure(x,anchor,bias,valid,observe)
        if observe:
            out,records=result
            from .health import publish
            publish(self.index,x,anchor,bias,valid,before,records)
            return out
        return result
