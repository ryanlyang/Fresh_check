"""Per-particle affine-gain RMS normalization, without bias."""
import torch
from torch import nn
from .observations import real_dtype,typed,observe

class RMSNorm(nn.Module):
    def __init__(self,width):super().__init__();self.gain=nn.Parameter(torch.ones(width))
    @torch.profiler.record_function('particle_field.normalization')
    def forward(self,value):
        with torch.autocast(value.device.type,enabled=False):
            x=value.to(real_dtype(value));den=(x.square().mean(-1,keepdim=True)+1e-5).sqrt()
            observe('normalization',denominator=den,gain=self.gain)
            return typed('rms',x/den*self.gain)
