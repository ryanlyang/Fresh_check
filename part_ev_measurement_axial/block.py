"""One fixed family -> particle -> FFN stage, preserving four persistent states."""
import math
import torch
from torch import nn
from .attention import FamilyAttention,ParticleAttention,norm,dropout,dtype

class AxialStage(nn.Module):
    def __init__(self,query_chunk=32,*,identity=False):
        super().__init__()
        self.family_norm=nn.ModuleList(nn.LayerNorm(64,eps=1e-5) for _ in range(4))
        self.particle_norm=nn.ModuleList(nn.LayerNorm(64,eps=1e-5) for _ in range(4))
        self.ffn_norm=nn.ModuleList(nn.LayerNorm(64,eps=1e-5) for _ in range(4))
        self.family=FamilyAttention(identity=identity);self.particle=ParticleAttention(query_chunk)
        self.ffn=nn.ModuleList(nn.ModuleList([nn.Linear(64,256),nn.Linear(256,64)]) for _ in range(4))

    @staticmethod
    def normalized(h,norms,valid):
        return torch.stack([norm(h[:,:,g],ln.weight,ln.bias) for g,ln in enumerate(norms)],2).masked_fill(~valid[...,None,None],0)

    def forward(self,h,z,bias,valid,*,checkpointed=True,masks=None,messages=True):
        alpha=1/math.sqrt(24);invalid=~valid[...,None,None]
        mask=lambda key:None if masks is None else masks[key]
        u=self.normalized(h,self.family_norm,valid)
        u=(h+alpha*dropout(self.family(u,valid,masks),self.training,mask('family_output'))).masked_fill(invalid,0)
        v=self.normalized(u,self.particle_norm,valid)
        v=(u+alpha*dropout(self.particle(v,z,bias,valid,checkpointed=checkpointed,masks=masks,messages=messages),self.training,mask('particle_output'))).masked_fill(invalid,0)
        w=self.normalized(v,self.ffn_norm,valid)
        with torch.profiler.record_function('axial.ffn'):
            hidden=torch.stack([torch.nn.functional.gelu(self.ffn[g][0](w[:,:,g]),approximate='none') for g in range(4)],2)
            hidden=dropout(hidden.contiguous(),self.training,mask('ffn_activation'))
            output=torch.stack([self.ffn[g][1](hidden[:,:,g]) for g in range(4)],2).to(dtype(h))
            return (v+alpha*dropout(output.contiguous(),self.training,mask('ffn_output'))).masked_fill(invalid,0)
