"""Immutable compact frame views and directed checkpointed pair encoding."""
from dataclasses import dataclass
from functools import partial
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .config import PHYS as P
from .geometry import construct
from .observations import observe

@dataclass(frozen=True)
class FrameBundle:
    source:str
    ell:torch.Tensor
    z:torch.Tensor
    direction:torch.Tensor
    availability:torch.Tensor
    h:torch.Tensor
    c:torch.Tensor
    globals:torch.Tensor
    valid:torch.Tensor
    active:torch.Tensor
    healthy:torch.Tensor

    def arguments(self,frame):
        return (self.ell[:,frame],self.z[:,frame],self.direction[:,frame],self.availability[:,frame],
            self.h[:,frame],self.c[:,frame],self.globals[:,frame],self.valid,self.active)

def pair_features(ell,z,direction,availability,h,c,globals,valid,active,*,start,stop):
    """One frame and receiver tile, preserving directed i/j roles and self edges."""
    with torch.autocast(z.device.type,enabled=False):
        cos=torch.einsum('bqc,bnc->bqn',direction[:,start:stop],direction)
        healthy=torch.isfinite(cos).all()&((cos>=-1-P['cosine_roundoff'])&(cos<=1+P['cosine_roundoff'])).all()
        cosine=cos.clamp(-1,1)
        distance=.5*(1-cosine)*availability[:,start:stop,None]*availability[:,None,:]
        diagonal=torch.arange(start,stop,device=z.device)[:,None]==torch.arange(z.shape[1],device=z.device)[None,:]
        distance=distance.masked_fill(diagonal[None],0)
        zi,zj=z[:,start:stop,None],z[:,None,:]
        balance=(zi-zj)/(zi+zj+P['eps_z'])
        B,Q,N=distance.shape
        receiver=lambda x:x[:,start:stop,None].expand(B,Q,N)
        sender=lambda x:x[:,None,:].expand(B,Q,N)
        fields=[receiver(ell),sender(ell),balance,zi+zj,distance,torch.log1p(64*distance)/math.log(65),
            receiver(h),sender(h),receiver(availability),sender(availability),receiver(c),sender(c)]
        fields.extend(globals[:,i,None,None].expand(B,Q,N) for i in range(6))
        phi=torch.stack(fields,-1)
        pair=valid[:,start:stop,None]&valid[:,None,:]&active[:,None,None]
        return phi,pair,healthy&torch.isfinite(phi).all()

class FrameStage(nn.Module):
    def __init__(self,name,*,chunk=64,checkpointed=True):
        super().__init__();self.name=name;self.chunk=chunk;self.checkpointed=checkpointed
        self.score1=nn.Linear(384,64);self.score2=nn.Linear(64,1)
        self.encoder1=nn.Linear(18,32);self.encoder2=nn.Linear(32,32)
        for module in (self.score1,self.score2,self.encoder1,self.encoder2):
            nn.init.xavier_uniform_(module.weight);nn.init.zeros_(module.bias)

    def coefficients(self,H,prepared):
        dtype=self.score1.weight.dtype
        if dtype not in (torch.float32,torch.float64):raise ValueError('FP32 masters or explicit double oracle required')
        with torch.profiler.record_function('frames.scorer'),torch.autocast(H.device.type,enabled=False):
            hidden=H.to(dtype).masked_fill(~prepared.valid[:,:,None],0)
            X=F.layer_norm(hidden,(128,),eps=1e-5).masked_fill(~prepared.valid[:,:,None],0)
            mean=X.sum(1)/prepared.count.clamp_min(1)[:,None]
            energy_mean=(prepared.q[:,:,0].to(dtype)[:,:,None]*X).sum(1)
            inputs=torch.cat((X,mean[:,None].expand_as(X),energy_mean[:,None].expand_as(X)),2)
            raw=self.score2(F.gelu(self.score1(inputs))).squeeze(-1)
            healthy=torch.isfinite(raw).all(1)&torch.isfinite(X).all((1,2))
            safe=torch.where(torch.isfinite(raw),raw,torch.zeros_like(raw))
            b=P['score_bound']*torch.tanh(safe/P['score_bound'])
            first=(P['coefficient_floor']+P['coefficient_span']*torch.sigmoid(b)).double()
            # Complement in FP64: two independent FP32 roundings need not sum
            # to one to FP64 tolerance. The scorer/tanh/sigmoid stay FP32.
            c=torch.stack((first,1-first),1).masked_fill(~prepared.valid[:,None,:],0)
            observe(self.name+'.scorer',X,inputs,raw,b)
            return c,healthy

    def encode_chunk(self,*args,start,stop):
        with torch.profiler.record_function('frames.pair_features'):
            phi,pair,healthy=pair_features(*args,start=start,stop=stop);observe(self.name+'.pair_features',phi)
        with torch.profiler.record_function('frames.encoder'):
            a=self.encoder1(phi)
            dtype=self.encoder1.weight.dtype
            with torch.autocast(phi.device.type,enabled=False):a=F.gelu(a.to(dtype))
            b=self.encoder2(a)
            with torch.autocast(phi.device.type,enabled=False):
                value=F.gelu(F.layer_norm(b.to(dtype),(32,),eps=1e-5)).masked_fill(~pair[:,:,:,None],0)
                observe(self.name+'.encoder_output',value)
                return value,healthy&torch.isfinite(value).all()

    def encode(self,bundle):
        if bundle.source!=self.name:raise ValueError('Frame stage source changed')
        pieces=[];healthy=bundle.healthy.all();N=bundle.z.shape[-1]
        for start in range(0,N,self.chunk):
            stop=min(start+self.chunk,N);fn=partial(self.encode_chunk,start=start,stop=stop)
            frames=[]
            for frame in (0,1):
                args=bundle.arguments(frame)
                value,flags=checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=True) if (
                    self.checkpointed and self.training and torch.is_grad_enabled()) else fn(*args)
                frames.append(value);healthy=healthy&flags
            pieces.append(.5*(frames[0]+frames[1]))
        bank=torch.cat(pieces,1)
        return bank,healthy

    def forward(self,H,prepared):
        c,healthy=self.coefficients(H,prepared);core=construct(prepared,c,self.name)
        dtype=self.encoder1.weight.dtype
        bundle=FrameBundle(self.name,*(x.to(dtype) for x in (core.ell,core.z,core.direction,core.availability,
            core.h,core.c,core.globals)),prepared.valid,core.active,core.healthy&healthy)
        bank,flags=self.encode(bundle)
        return bank,bundle,flags
