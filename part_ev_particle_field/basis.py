"""264 real Chebyshev/Fourier functions; no image or inverse Gram matrix."""
import math
import torch
from .observations import typed,real_dtype

@torch.profiler.record_function('particle_field.basis')
def basis(eta,phi,*,eta_modes=8,phi_frequencies=16):
    with torch.autocast(eta.device.type,enabled=False):
        dtype=real_dtype(eta)
        x=typed('eta_compactification',(2/math.pi)*torch.atan(eta.double()/.3))
        phase=typed('phi_modular',torch.remainder(phi.double()+math.pi,2*math.pi)-math.pi)
        xx=x.to(dtype);phase=phase.to(dtype)
        ys=[torch.ones_like(xx)]
        if eta_modes>1:ys.append(xx)
        for _ in range(2,eta_modes):ys.append(2*xx*ys[-1]-ys[-2])
        y=torch.stack([v if i==0 else math.sqrt(2)*v for i,v in enumerate(ys)],-1)
        frequency=torch.arange(1,phi_frequencies+1,device=phi.device,dtype=dtype)
        angle=phase[...,None]*frequency
        pairs=math.sqrt(2)*torch.stack((torch.cos(angle),torch.sin(angle)),-1)
        p=torch.cat((torch.ones_like(phase[...,None]),pairs.flatten(-2)),-1)
        return typed('basis',y[...,None]*p[...,None,:])
