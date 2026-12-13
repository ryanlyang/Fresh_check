"""Mask-safe shared geometry, constructed once and passed as explicit inputs."""
import math
import torch
from .basis import basis
from .observations import finite,typed,observe,real_dtype,target

@torch.profiler.record_function('particle_field.geometry')
def geometry(points,energy,valid,*,eta_modes=8,phi_frequencies=16,tile=32):
    if (points.shape!=(*valid.shape,2) or energy.shape!=valid.shape or valid.dtype!=torch.bool
            or not bool(valid.any(-1).all())):raise ValueError('Aligned nonempty already-trimmed geometry required')
    with torch.autocast(points.device.type,enabled=False):
        p=torch.where(valid[...,None],points,0);e=torch.where(valid,energy,0)
        finite(p,'valid angular coordinates');finite(e,'valid energies')
        if bool((e<0).any()):raise ValueError('Negative valid energy; audit incompatibility, never repair')
        dtype=real_dtype(points);raw_e=e.double();total=typed('energy_total',raw_e.sum(-1))
        n=valid.sum(-1);fractions=(raw_e/(total[:,None]+1)).to(dtype);floor=(1/(total+1)).to(dtype)
        psi=basis(p[...,0],p[...,1],eta_modes=eta_modes,phi_frequencies=phi_frequencies)
        psi=torch.where(valid[...,None,None],psi,0)
        kernel=local_kernel(p,valid,tile=tile).to(dtype)
        if target() is not None:
            with torch.no_grad():observe('geometry',count=n.to(dtype),energy_log=torch.log1p(total/20),basis=psi,local_mass=kernel.sum(-1)[valid])
        return psi,kernel,raw_e,total,fractions,floor,n

def local_kernel(points,valid,*,tile=32):
    with torch.autocast(points.device.type,enabled=False):
        p=torch.where(valid[...,None],points.double(),0);rows=[];length=p.shape[1]
        phi=torch.remainder(p[...,1]+math.pi,2*math.pi)-math.pi
        for start in range(0,length,tile):
            stop=min(start+tile,length)
            deta=p[:,start:stop,0,None]-p[:,None,:,0]
            # Outside |deta|<rho the exact compact kernel is zero. Avoid an
            # unnecessary overflowing square in the already-zero branch.
            near=deta.abs()<.2;safe=torch.where(near,deta,0)
            dphi=phi[:,start:stop,None]-phi[:,None,:]
            distance=typed('local_geometry',safe.square()+4*torch.sin(dphi/2).square())
            weight=(1-distance/.2**2).clamp_min(0).pow(3)
            keep=valid[:,start:stop,None]&valid[:,None,:]&near
            keep=keep&(torch.arange(start,stop,device=p.device)[:,None]!=torch.arange(length,device=p.device)[None,:])
            rows.append(torch.where(keep,weight,0))
        return torch.cat(rows,1)
