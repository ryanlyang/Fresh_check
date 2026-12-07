"""Pure late radiation readout; all physical state belongs to this forward."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .config import SCIENCE as C
from .geometry import prepare,finite
from .axes import refine
from .antenna import tile,PAIRS
from .observations import typed,record,record_health


class RadiationHead(nn.Module):
    def __init__(self,*,checkpointed=True):
        super().__init__();self.checkpointed=checkpointed
        self.norm=nn.LayerNorm(128)
        self.view_hidden=nn.Linear(128,64);self.view_out=nn.Linear(64,32)
        self.pair_hidden=nn.Linear(356,128);self.pair_middle=nn.Linear(128,64);self.pair_out=nn.Linear(64,32)
        self.fusion_hidden=nn.Linear(199,128);self.output=nn.Linear(128,10)
        for module in self.modules():
            if isinstance(module,nn.Linear):nn.init.xavier_uniform_(module.weight);nn.init.zeros_(module.bias)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def linear(self,module,x):return finite(module(x),'neural preactivation')

    def encode(self,features):
        with torch.profiler.record_function('radiation.pair_encoder'):
            a=F.silu(self.linear(self.pair_hidden,features.float()))
            a=F.silu(self.linear(self.pair_middle,a))
            return self.linear(self.pair_out,a).tanh()

    def forward_details(self,h,context,vectors,valid,*,core=None,alternative=False):
        with torch.autocast(h.device.type,enabled=False):
            with torch.profiler.record_function('radiation.views'):
                z=finite(self.norm(h.float()),'normalized contextual view')
                x=self.linear(self.view_out,F.silu(self.linear(self.view_hidden,z))).tanh()
                typed('neural',x)
                x64=x.double()  # One shared FP64 view, not one copy per pair tile.
            with torch.profiler.record_function('radiation.geometry'):
                g=prepare(vectors.transpose(1,2),valid)
            if core is None:
                with torch.profiler.record_function('radiation.seeds'):
                    from .axes import seeds
                    initial=seeds(g)
                axes=refine(x64,g,checkpointed=self.checkpointed,seed_data=initial)
                embed=[];gates=[];masses=[]
                # Every tile has immutable explicit tensor arguments. No feature-bank expansion.
                for start in range(0,6,2):
                    pairs=PAIRS[start:start+2]
                    def one(xx,ap,ac,am,asupport,aneff,ay,aphi,active,supported,
                            py,pphi,pt,total_pt,z,n,usable,*,pairs=pairs):
                        aa=dict(p=ap,c=ac,m=am,support=asupport,neff=aneff,y=ay,phi=aphi,
                                active=active,supported=supported)
                        gg=dict(y=py,phi=pphi,pt=pt,total_pt=total_pt,z=z,n=n,usable=usable)
                        features,gate,mass,_=tile(xx,gg,aa,pairs,alternative=alternative)
                        encoded=self.encode(features)
                        return gate[...,None].float()*encoded,gate,mass
                    args=(x64,axes['p'],axes['c'],axes['m'],axes['support'],axes['neff'],
                          axes['y'],axes['phi'],axes['active'],axes['supported'],g['y'],g['phi'],
                          g['pt'],g['total_pt'],g['z'],g['n'],g['usable'])
                    e,gg,mm=(checkpoint(one,*args,use_reentrant=False,preserve_rng_state=True)
                             if self.checkpointed and torch.is_grad_enabled() else one(*args))
                    embed.append(e);gates.append(gg);masses.append(mm)
                e=torch.cat(embed,1);gate=torch.cat(gates,1);mass=torch.cat(masses,1)
            else:
                # Independent finite-program implementation supplied only by disposable verification.
                axes,features,gate,mass=core(x64,vectors.transpose(1,2),valid,alternative=alternative)
                e=gate[...,None].float()*self.encode(features)
            with torch.profiler.record_function('radiation.fusion'):
                mean=e.mean(1);lme=(torch.logsumexp(2*e,1)-math.log(6))/2
                scalars=torch.stack((g['n'].double()/128,axes['active'].sum(-1).double()/4,
                    axes['support'].sum(-1)/torch.where(g['total_pt']>0,g['total_pt'],torch.ones_like(g['total_pt'])),
                    gate.mean(-1),gate.square().mean(-1),mass[...,0].mean(-1),mass[...,1].mean(-1)),-1)
                summary=torch.cat((mean,lme,scalars.float()),-1);typed('summaries',summary)
                joint=torch.cat((context.float(),summary),-1)
                raw=self.linear(self.output,F.silu(self.linear(self.fusion_hidden,joint)))
                jet_gate=-torch.expm1(torch.log1p(-gate).sum(-1))
                correction=jet_gate[:,None].float()*raw;typed('correction',correction)
                finite(correction,'residual correction')
            record_health(g,axes,gate)
            record(dict(input_lifts=g['lifted'].sum(-1),composite_lifts=axes['lifts'],
                direction_failures=axes['direction_failures'],active_axes=axes['active'].sum(-1),
                seed_ties=axes['ties'],seed_margins=axes['margins'],pair_gate=gate,
                softness_mass=mass,correction=correction))
            return correction,dict(axes=axes,gate=gate,mass=mass,summary=summary)

    def forward(self,h,context,vectors,valid):return self.forward_details(h,context,vectors,valid)[0]
