"""Two attention axes; one dropped particle distribution for all three value routes."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .config import EDGE_FACTOR
from .precision import scope

def dtype(x):return torch.float64 if x.dtype==torch.float64 else torch.float32

def norm(x,weight=None,bias=None):
    with torch.autocast(x.device.type,enabled=False),scope('axial.norm'):
        return F.layer_norm(x.to(dtype(x)),(x.shape[-1],),weight,bias,eps=1e-5)

def dropout(x,training,mask=None):
    if mask is not None:return x*mask.to(device=x.device,dtype=x.dtype)/.9
    return F.dropout(x,.1,training)

class FamilyAttention(nn.Module):
    def __init__(self,*,identity=False):
        super().__init__();self.identity=identity
        self.qkv=nn.Linear(64,64 if identity else 192,bias=False)
        self.output=nn.Linear(64,64)

    def forward(self,h,valid,masks=None):
        b,n,_,_=h.shape
        with torch.profiler.record_function('axial.family'):
            if self.identity:
                v=self.qkv(h).reshape(b,n,4,4,16).transpose(2,3)
                diagonal=v.new_ones((b,n,4,4),dtype=dtype(h))
                diagonal=dropout(diagonal,self.training,None if masks is None else masks['family_diagonal'])
                result=(diagonal[...,None].to(v.dtype)*v).transpose(2,3).reshape(b,n,4,64)
            else:
                q,k,v=self.qkv(h).reshape(b,n,4,3,4,16).unbind(3)
                q,k,v=(t.transpose(2,3) for t in (q,k,v))
                with scope('axial.qk'):scores=(q*.25)@k.transpose(-1,-2)
                with torch.autocast(h.device.type,enabled=False),scope('axial.softmax'):a=scores.to(dtype(h)).softmax(-1)
                a=dropout(a.contiguous(),self.training,None if masks is None else masks['family'])
                with scope('axial.value'):result=(a.to(v.dtype)@v).transpose(2,3).reshape(b,n,4,64)
            return self.output(result).to(dtype(h)).masked_fill(~valid[...,None,None],0)

class ParticleAttention(nn.Module):
    def __init__(self,query_chunk=32):
        super().__init__();self.query_chunk=query_chunk
        self.qkv=nn.ModuleList(nn.Linear(64,192,bias=False) for _ in range(4))
        self.output=nn.ModuleList(nn.Linear(64,64) for _ in range(4))
        self.ev=nn.Parameter(torch.empty(8,32,64))
        self.receiver=nn.Linear(256,32,bias=False);self.sender=nn.Linear(256,32,bias=False)
        self.edge=nn.Linear(64,32,bias=False)
        self.state_output=nn.Parameter(torch.empty(8,32,32))

    def tile(self,q,k,v,z,bias,p,s,valid,start,stop,probability_mask=None,*,messages=True):
        with torch.profiler.record_function('axial.particle'):
            with scope('axial.qk'):scores=(q[:,:,start:stop]*(1/math.sqrt(32)))@k.transpose(-1,-2)
            with torch.autocast(z.device.type,enabled=False):
                logits=scores.to(dtype(z))+bias[:,:,start:stop].to(dtype(z))
                with scope('axial.softmax'):a=logits.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
            a=dropout(a.contiguous(),self.training,probability_mask)
            with scope('axial.value'):ordinary=a.to(v.dtype)@v
            if not messages:return ordinary.to(dtype(z))
            zz=z[:,start:stop]
            # W is bias-free. 8 * W(x / 8) preserves the map and bounds the
            # normalized 64-vector's L2 norm by one at the GEMM input. Restore
            # units *after* promotion so tiny pair derivatives reach the FP16
            # GEMM backward multiplied by eight, before rounding to half.
            edge=self.edge(norm(zz) / EDGE_FACTOR).to(dtype(z)) * EDGE_FACTOR
            with torch.profiler.record_function('axial.state'),torch.autocast(z.device.type,enabled=False):
                r=F.gelu(norm(edge+p[:,start:stop,None]+s[:,None]+p[:,start:stop,None]*s[:,None]),approximate='none')
                pair=valid[:,start:stop,None]&valid[:,None]
                r=r.masked_fill(~pair[...,None],0)
                with scope('axial.pair_reduce'):
                    ev_pool=torch.einsum('bhij,bijc->bhic',a,zz.to(dtype(z)))
                    state_pool=torch.einsum('bhij,bijr->bhir',a,r)
            # These are learned contractions and remain autocast GEMMs.
            with scope('axial.message_projection'):
                ev=torch.einsum('hoc,bhic->bhio',self.ev,ev_pool).to(dtype(z))
                state=torch.einsum('hor,bhir->bhio',self.state_output,state_pool).to(dtype(z))
            return ordinary.to(dtype(z))+ev+state

    def forward(self,u,z,bias,valid,*,checkpointed=True,masks=None,messages=True):
        b,n,_,_=u.shape
        qkv=torch.stack([self.qkv[g](u[:,:,g]) for g in range(4)],2)
        q,k,v=qkv.reshape(b,n,4,3,2,32).unbind(3)
        q,k,v=(t.permute(0,2,3,1,4).reshape(b,8,n,32) for t in (q,k,v))
        x=norm(u.reshape(b,n,256))
        p=self.receiver(x).to(dtype(u));s=self.sender(x).to(dtype(u))
        tiles=[]
        for start in range(0,n,self.query_chunk):
            stop=min(start+self.query_chunk,n)
            pm=None if masks is None else masks['particle'][:,:,start:stop]
            def call(q,k,v,z,bias,p,s,valid,pm,start=start,stop=stop):
                return self.tile(q,k,v,z,bias,p,s,valid,start,stop,pm,messages=messages)
            args=(q,k,v,z,bias,p,s,valid,pm)
            if checkpointed and self.training and torch.is_grad_enabled():
                tiles.append(checkpoint(call,*args,use_reentrant=False,preserve_rng_state=True))
            else:tiles.append(call(*args))
        result=torch.cat(tiles,2).reshape(b,4,2,n,32).permute(0,3,1,2,4).reshape(b,n,4,64)
        output=torch.stack([self.output[g](result[:,:,g]) for g in range(4)],2).to(dtype(u))
        return output.masked_fill(~valid[...,None,None],0)
