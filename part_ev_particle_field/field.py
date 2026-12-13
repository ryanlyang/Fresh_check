"""Factorized signed real-pair exchange; no particle-mode-channel broadcast."""
import torch
from torch import nn
from .observations import typed,observe,threshold,real_dtype,target

class Field(nn.Module):
    def __init__(self,channels=32,rank=8,eta_modes=8,phi_frequencies=16):
        super().__init__();self.channels=channels;self.rank=rank;self.eta_modes=eta_modes;self.phi_frequencies=phi_frequencies
        self.U=nn.Parameter(torch.empty(2,channels,rank));self.D=nn.Parameter(torch.empty(2,rank,channels))
        self.theta_R=nn.Parameter(torch.empty(2,phi_frequencies+1,rank,eta_modes,eta_modes))
        self.theta_I=nn.Parameter(torch.empty(2,phi_frequencies,rank,eta_modes,eta_modes))

    def forward(self,z,mu,psi,*,intermediates=False):
        with torch.autocast(z.device.type,enabled=False):
            z=z.to(real_dtype(z));b,n,a,f=psi.shape;flat=psi.reshape(b,n,a*f)
            with torch.profiler.record_function('particle_field.analysis'):
                c=typed('coefficients',torch.stack([torch.bmm(flat.transpose(1,2),mu[:,s,:,None]*z) for s in range(2)],1).reshape(b,2,a,f,self.channels))
            with torch.profiler.record_function('particle_field.filter'):
                q=typed('filter_rank',torch.einsum('src,dsafc->dsafr',self.D,c))
                zero=torch.einsum('srab,dsbr->dsar',self.theta_R[:,0],q[:,:,:,0,:])
                qc,qs=q[:,:,:,1::2,:],q[:,:,:,2::2,:]
                cr=torch.einsum('smrab,dsbmr->dsamr',self.theta_R[:,1:],qc)
                ci=torch.einsum('smrab,dsbmr->dsamr',self.theta_I,qs)
                sr=torch.einsum('smrab,dsbmr->dsamr',self.theta_R[:,1:],qs)
                si=torch.einsum('smrab,dsbmr->dsamr',self.theta_I,qc)
                responses=typed('filter_response',torch.cat((zero.unsqueeze(3),torch.stack((cr+ci,sr-si),4).flatten(3,4)),3))
                delta=torch.einsum('scr,dsafr->dsafc',self.U,responses)
                filtered=typed('filtered_coefficients',c+delta)
            with torch.profiler.record_function('particle_field.return'):
                out=typed('field_return',torch.stack([torch.bmm(flat,filtered[:,s].reshape(b,a*f,self.channels))/(a*f) for s in range(2)],2))
            if target() is not None:
                with torch.no_grad():
                    scale=torch.stack([torch.bmm(flat.abs().transpose(1,2),(mu[:,s,:,None]*z).abs()) for s in range(2)],1)
                    observe('field',coefficient=c,correction=delta,real_response=cr,imag_response=ci,returned=out,
                        U=self.U,D=self.D,theta_R=self.theta_R,theta_I=self.theta_I,
                        constant_error=(c[:,:,0,0,0]-1).abs(),absolute_summand_scale=scale)
            threshold('coefficient_near_zero',c,low=1e-6)
            return (out,c,filtered,q,responses) if intermediates else out

@torch.profiler.record_function('particle_field.local')
def local_contrast(z,kernel,valid):
    with torch.autocast(z.device.type,enabled=False):
        values=z[...,1:].to(real_dtype(z));mass=kernel.sum(-1,keepdim=True)
        out=(torch.bmm(kernel,values)-mass*values)/(1+mass)
        out=typed('local_contrast',torch.where(valid[...,None],out,0))
        observe('local',neighbor_mass=mass,contrast=out)
        return out
