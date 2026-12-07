"""H6 common-origin feedback and invariant residual readout, no new inputs."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .geometry import measurements,position,robust
from .fitting import fit,tangent,support,deleted
from .observations import typed


class OriginHead(nn.Module):
    def __init__(self,*,checkpointed=True):
        super().__init__();self.checkpointed=checkpointed
        self.norm=nn.LayerNorm(128)
        self.phi_hidden=nn.Linear(128,64);self.phi_out=nn.Linear(64,32)
        self.queries=nn.Parameter(torch.empty(6,32))
        self.slot_hidden=nn.Linear(48,64);self.slot_out=nn.Linear(64,32)
        self.particle_hidden=nn.Linear(44,64);self.particle_out=nn.Linear(64,128)
        self.score_hidden=nn.Linear(164,64);self.output=nn.Linear(64,10)
        for module in self.modules():
            if isinstance(module,nn.Linear):nn.init.xavier_uniform_(module.weight);nn.init.zeros_(module.bias)
        nn.init.normal_(self.queries,std=.1)
        for module in (self.particle_out,self.output):nn.init.zeros_(module.weight);nn.init.zeros_(module.bias)

    def forward(self,h,features,vectors,valid,*,fit_function=fit):
        with torch.autocast(h.device.type,enabled=False):
            with torch.profiler.record_function('origin.geometry'):
                m=measurements(features,vectors,valid)
            phi=self.phi_out(F.silu(self.phi_hidden(self.norm(h.float())))).tanh()
            logits=2*(phi@self.queries.T/(32**.5)).tanh()
            typed('neural',phi)
            run=lambda value:fit_function(value,m)
            w,a=checkpoint(run,logits,use_reentrant=False) if self.checkpointed and torch.is_grad_enabled() else run(logits)
            weights=a[...,:4].transpose(1,2)
            t=tangent(w,weights,m);mass,neff,gamma,gate=support(w,a,m,t)
            innovations=deleted(w,weights,m,t,checkpointed=self.checkpointed)
            with torch.profiler.record_function('origin.summaries'):
                v,_=position(w);q=m.usable[:,None].double()
                denom=mass.clamp_min(1e-6)
                mean=lambda values:(weights[...,None]*values).sum(2)/denom[...,None]
                coord_denom=(weights[...,None]*q).sum(2).clamp_min(1e-6)
                coord_mean=lambda values:(weights[...,None]*q*values).sum(2)/coord_denom
                rnorm=innovations.div(4).tanh();rho=robust(innovations)[0];rho=rho/(1+rho)
                mean_phi=mean(phi.double()[:,None])
                saturated=(m.observed.abs()>=1-2**-20)[:,None].double()
                fractions=mean(saturated);usable=mean(q)
                scalars=torch.stack((mass.log1p(),neff/(1+neff),gamma,gate,
                    torch.linalg.vector_norm(v,dim=-1).log1p(),torch.linalg.vector_norm(v[...,:2],dim=-1)/20,
                    (v*m.jet_direction[:,None]).sum(-1)/20,v[...,2].abs()/20),-1)
                slot=torch.cat((mean_phi,scalars,coord_mean(rnorm),coord_mean(rho),fractions,usable),-1).float()
                e=gate[...,None].float()*self.slot_out(F.silu(self.slot_hidden(slot))).tanh()
                tile=torch.cat((e[:,:,None].expand(-1,-1,h.shape[1],-1),
                    gate[...,None,None]*(rnorm),gate[...,None,None]*rho,
                    torch.stack((gate,gate*neff/(1+neff),gate*mass/(1+mass),gate*gamma),-1)[:,:,None].expand(-1,-1,h.shape[1],-1)),dim=-1)
                per_track=(weights[...,None]*tile).sum(1)
                packet=torch.cat((per_track,a[...,4:6],m.usable.double()),-1).float()
                packet=torch.where(m.eligible[...,None],packet,torch.zeros_like(packet))
                local_gate=(weights*gate[...,None]).sum(1).float()
                jet_gate=(m.eligible.sum(-1)>=3).float()
                delta=self.particle_out(F.silu(self.particle_hidden(packet)))
                delta=delta*(jet_gate[:,None]*m.eligible*local_gate)[...,None]
                count=m.eligible.sum(-1).clamp_min(1)
                fraction=m.eligible.sum(-1)/valid.sum(-1).clamp_min(1)
                route_mean=(a[...,4:6]*m.eligible[...,None]).sum(1)/count[...,None]
                global_features=torch.cat((e.mean(1),fraction[:,None],route_mean,gate.mean(-1,keepdim=True)),dim=-1).float()
                global_gate=jet_gate*(1-(1-gate).prod(-1)).float()
                typed('summaries',global_features)
                return delta,global_features,global_gate

    def classify(self,context,global_features,gate):
        with torch.autocast(context.device.type,enabled=False),torch.profiler.record_function('origin.readout'):
            value=self.output(F.silu(self.score_hidden(torch.cat((context.float(),global_features),-1))))
            return typed('correction',value*gate[:,None])
