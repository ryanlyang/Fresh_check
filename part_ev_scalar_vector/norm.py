"""Separate positive observer-conditioned scalar and vector RMS normalizers."""
import torch
from torch import nn
from .geometry import dtype,norm2
from .observations import finite,typed,observe,RECORD

@torch.profiler.record_function('scalar_vector.scalar_norm')
def scalar_norm(s,gain=None):
    with torch.autocast(s.device.type,enabled=False):
        x=finite(s.to(dtype(s)),'scalar norm input');den=finite((x.square().mean(-1,keepdim=True)+1e-5).sqrt(),'scalar norm denominator')
        result=x/den
        if gain is not None:result=result*gain
        if RECORD.get() is not None:
            with torch.no_grad():
                observe('normalization',scalar_denominator=den,scalar_gain=torch.ones(1,device=x.device) if gain is None else gain)
        return typed('scalar_norm',finite(result,'scalar normalization'))

@torch.profiler.record_function('scalar_vector.vector_norm')
def vector_norm(v,observer,gain=None,*,lab=True):
    with torch.autocast(v.device.type,enabled=False):
        x=v.to(dtype(v));squares=norm2(x,observer,lab=lab)
        den=finite((squares.mean(-1,keepdim=True)/4+1e-5).sqrt(),'vector norm denominator')
        result=x/den[...,None]
        if gain is not None:result=result*gain[...,None]
        if RECORD.get() is not None:
            with torch.no_grad():
                observe('normalization',vector_denominator=den,vector_gain=torch.ones(1,device=x.device) if gain is None else gain,components=x.abs(),observer_norm=squares)
        return typed('vector_norm',finite(result,'vector normalization'))

class Norm(nn.Module):
    def __init__(self,width,vector_width):
        super().__init__();self.scalar_gain=nn.Parameter(torch.ones(width));self.vector_gain=nn.Parameter(torch.ones(vector_width))
    def forward(self,s,v,observer,lab=True):
        return scalar_norm(s,self.scalar_gain),vector_norm(v,observer,self.vector_gain,lab=lab)
