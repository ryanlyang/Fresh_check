"""Refreshed field analysis followed by masked nonlinear particle updates."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .norm import RMSNorm
from .field import Field,local_contrast
from .measures import measures
from .observations import real_dtype,typed,finite,observe,block_scope,target

def dropout(value,p,training,mask=None):
    if not training:return value
    if mask is None:mask=(torch.rand(value.shape,device=value.device,dtype=torch.float32)>=p).to(value.dtype)/(1-p)
    if mask.shape!=value.shape:raise ValueError('Explicit dropout shape changed')
    return value*mask

class Block(nn.Module):
    def __init__(self,width=128,channels=32,rank=8,eta_modes=8,phi_frequencies=16,depth=12,index=0):
        super().__init__();self.alpha=1/math.sqrt(2*depth);self.index=index
        self.norm1=RMSNorm(width);self.value=nn.Linear(width,channels-1);self.score=nn.Linear(width,1)
        self.field=Field(channels,rank,eta_modes,phi_frequencies);self.fusion=nn.Linear(3*channels+3,width)
        self.norm2=RMSNorm(width);self.up=nn.Linear(width,3*width);self.gate=nn.Linear(width,3*width);self.down=nn.Linear(3*width,width)

    @torch.profiler.record_function('particle_field.block')
    def forward(self,h,valid,psi,kernel,raw_energy,total,fractions,floor,count,masks=None):
        with block_scope(self.index):
            dtype=real_dtype(h);x=self.norm1(h);mapped=self.value(x).to(dtype);score=self.score(x).squeeze(-1).to(dtype)
            with torch.autocast(h.device.type,enabled=False):
                z=typed('values',torch.cat((torch.ones_like(mapped[...,:1]),torch.tanh(mapped)),-1))
                z=torch.where(valid[...,None],z,0)
            mu,stats=measures(score,valid,raw_energy,total,fractions,floor,count)
            returned=self.field(z,mu,psi);local=local_contrast(z,kernel,valid)
            fused=torch.cat((returned.flatten(-2),local,stats[:,None].expand(-1,h.shape[1],-1)),-1)
            ds=self.fusion(fused).to(dtype);ds=dropout(ds,.1,self.training,None if masks is None else masks[0])
            with torch.autocast(h.device.type,enabled=False):
                h1=torch.where(valid[...,None],h+self.alpha*ds,0)
                if target() is not None:
                    with torch.no_grad():observe('updates',field_ratio=(ds.norm(dim=-1)/(h.norm(dim=-1)+1e-6))[valid])
            with torch.profiler.record_function('particle_field.ffn'):
                x=self.norm2(h1);up=F.gelu(self.up(x),approximate='none');gate=self.gate(x)
                with torch.autocast(h.device.type,enabled=False):hidden=typed('glu',up.to(dtype)*gate.to(dtype))
                df=self.down(hidden).to(dtype);df=dropout(df,.1,self.training,None if masks is None else masks[1])
                with torch.autocast(h.device.type,enabled=False):
                    result=typed('residual',torch.where(valid[...,None],h1+self.alpha*df,0))
                    if target() is not None:
                        with torch.no_grad():observe('updates',ffn_ratio=(df.norm(dim=-1)/(h1.norm(dim=-1)+1e-6))[valid])
                return finite(result,'block residual')
