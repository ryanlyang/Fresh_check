"""One shared scalar/vector attention and component-shared vector channel maps."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import dtype
from .norm import scalar_norm,vector_norm
from .observations import finite,typed,observe,RECORD
from .config import POLICY

class VectorLinear(nn.Linear):
    def __init__(self,source,target):super().__init__(source,target,bias=False)
    @torch.profiler.record_function('scalar_vector.vector_linear')
    def forward(self,v):
        with torch.autocast(v.device.type,enabled=False):
            result=F.linear(v.to(dtype(v)).transpose(-1,-2),self.weight).transpose(-1,-2)
            return typed('vector_linear',finite(result,'vector linear'))

def dropout(value,p,training,*,vector=False,mask=None):
    if not training or not p:return value
    shape=(*value.shape[:-1],1) if vector else value.shape
    if mask is None:mask=(torch.rand(shape,device=value.device,dtype=torch.float32)>=p).to(value.dtype)/(1-p)
    if tuple(mask.shape)!=tuple(shape):raise ValueError('Dropout fixture shape mismatch')
    return value*mask

class Attention(nn.Module):
    def __init__(self,width=128,vector_width=32,heads=8,query_chunk=32,p=.1):
        super().__init__()
        if width%heads or vector_width%heads:raise ValueError('Widths must divide heads')
        self.width=width;self.vector_width=vector_width;self.heads=heads;self.query_chunk=query_chunk;self.p=p
        self.qkv_s=nn.Linear(width,3*width,bias=False);self.qkv_v=VectorLinear(vector_width,3*vector_width)
        self.out_s=nn.Linear(width,width);self.out_v=VectorLinear(vector_width,vector_width)

    @torch.profiler.record_function('scalar_vector.attention')
    def forward(self,s,v,valid,observer,lab=True,masks=None):
        batch,length,_=s.shape;ds=self.width//self.heads;dv=self.vector_width//self.heads
        with torch.profiler.record_function('scalar_vector.scalar_projection'):
            raw_s=self.qkv_s(s).reshape(batch,length,3,self.heads,ds).permute(2,0,3,1,4)
        raw_v=self.qkv_v(v).reshape(batch,length,3,self.heads,dv,4).permute(2,0,3,1,4,5)
        qs,ks,vs=(scalar_norm(x) for x in raw_s.unbind(0))
        qv,kv,vv=(vector_norm(x,observer,lab=lab) for x in raw_v.unbind(0))
        with torch.no_grad():
            sn=torch.stack([x.square().sum(-1).max() for x in (qs,ks,vs)]).max()
            from .geometry import norm2
            vn=torch.stack([norm2(x,observer,lab=lab).sum(-1).max() for x in (qv,kv,vv)]).max()
            if bool((sn>ds+POLICY['head_norm_slack'])|(vn>4*dv+POLICY['head_norm_slack'])):
                raise FloatingPointError('Normalized attention head bound')
            observe('head_norms',scalar=sn,vector=vn)
        with torch.autocast(s.device.type,enabled=False):
            # The signed component flattening is exactly the sum of four-vector contractions.
            metric=s.new_tensor([1,-1,-1,-1],dtype=dtype(s))
            qvf=(qv*metric).flatten(-2);kvf=kv.flatten(-2);vvf=vv.flatten(-2)
            outputs_s=[];outputs_v=[]
            for start in range(0,length,self.query_chunk):
                stop=min(start+self.query_chunk,length)
                with torch.profiler.record_function('scalar_vector.logits'):
                    logits=(qs[:,:,start:stop]@ks.transpose(-1,-2)+qvf[:,:,start:stop]@kvf.transpose(-1,-2))/math.sqrt(ds+4*dv)
                finite(logits,'attention logits');typed('attention_logits',logits)
                if bool((logits.abs()>math.sqrt(ds+4*dv)+POLICY['logit_slack']).any()):raise FloatingPointError('Attention logit bound')
                with torch.profiler.record_function('scalar_vector.softmax'):
                    probabilities=torch.softmax(logits.masked_fill(~valid[:,None,None,:],-torch.inf),-1)
                error=(probabilities.sum(-1)-1).abs()
                if bool((error>POLICY['row_sum_atol']).any()):raise FloatingPointError('Attention row sum')
                typed('softmax',probabilities)
                weights=dropout(probabilities,self.p,self.training,mask=None if masks is None else masks['attention'][:,:,start:stop])
                with torch.profiler.record_function('scalar_vector.value_sums'):
                    outputs_s.append(weights@vs);outputs_v.append(weights@vvf)
                observe('attention',row_residual=error,logit_abs=logits.abs(),jet_mass=probabilities[...,0])
                if RECORD.get() is not None:
                    with torch.no_grad():
                        safe=torch.where(probabilities>0,probabilities,torch.ones_like(probabilities))
                        observe('attention',entropy=-(probabilities*safe.log()).sum(-1),particle_mass=probabilities[...,1:].sum(-1))
            out_s=torch.cat(outputs_s,2).transpose(1,2).reshape(batch,length,self.width)
            out_v=torch.cat(outputs_v,2).transpose(1,2).reshape(batch,length,self.vector_width,4)
            typed('attention_values',out_v)
        projected_s=self.out_s(out_s);projected_v=self.out_v(out_v)
        projected_s=projected_s.to(dtype(s));projected_v=projected_v.to(dtype(s))
        return (dropout(projected_s,self.p,self.training,mask=None if masks is None else masks['attn_scalar']),
                dropout(projected_v,self.p,self.training,vector=True,mask=None if masks is None else masks['attn_vector']))
