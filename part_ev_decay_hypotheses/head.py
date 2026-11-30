"""Complete compact views, once-shared pairs, streamed combinations and fusion."""
from functools import partial
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from . import geometry as G
from .slots import SlotCore,norm,neural_dtype
from .hypotheses import Encoder,Tables
from .pooling import FamilyPool,log_support,initial,merge,finish
from .checkpointing import pure_checkpoint
from .precision import observe
from .scopes import scope

class Views(NamedTuple):
    raw:torch.Tensor
    slots:torch.Tensor
    momenta:torch.Tensor
    gram:torch.Tensor
    rho:torch.Tensor
    jet:torch.Tensor
    count:torch.Tensor
    entropy:torch.Tensor
    healthy:torch.Tensor
    statistics:torch.Tensor

class DecayHead(nn.Module):
    def __init__(self,*,checkpointed=True,chunk=32):
        super().__init__();self.checkpointed=checkpointed;self.chunk=chunk
        self.core=SlotCore();self.slot=nn.Linear(264,64);self.slot_norm=nn.LayerNorm(64,eps=1e-5)
        self.pair=Encoder(204);self.nested=Encoder(206);self.twopair=Encoder(204)
        self.tables=Tables();self.pools=nn.ModuleDict({f:FamilyPool() for f in ('pair','nested','twopair')})
        self.hidden=nn.Linear(715,128);self.output=nn.Linear(128,10,bias=False)
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:nn.init.zeros_(m.bias)
            if isinstance(m,nn.LayerNorm):nn.init.ones_(m.weight);nn.init.zeros_(m.bias)
        with torch.no_grad():
            for weight in (self.core.gru.weight_ih,self.core.gru.weight_hh):
                for gate in weight.chunk(3):nn.init.xavier_uniform_(gate)
            nn.init.zeros_(self.core.gru.bias_ih);nn.init.zeros_(self.core.gru.bias_hh)
            nn.init.zeros_(self.output.weight)

    def call(self,fn,*args):
        return pure_checkpoint(fn,*args) if self.checkpointed and self.training and torch.is_grad_enabled() else fn(*args)

    def views(self,hidden,z,p,valid):
        state,a,healthy=self.core(hidden,z,p,valid)
        physical=G.reduce(a,hidden,p,valid);dtype=neural_dtype(hidden)
        with torch.autocast(hidden.device.type,enabled=False):
            d=G.slot_descriptor(physical)
            raw=torch.cat((physical.content.to(dtype),norm(self.core.slot_norm,state),d.to(dtype)),-1)
        with scope('slot_encoder'):slots=norm(self.slot_norm,F.gelu(self.slot(raw)).to(dtype))
        with torch.autocast(hidden.device.type,enabled=False):slots=slots*physical.rho[...,None].to(dtype)
        healthy=healthy&physical.healthy&torch.isfinite(raw).all()&torch.isfinite(slots).all()
        return Views(raw,slots,physical.momenta,physical.gram,physical.rho,physical.jet,
            valid.sum(-1),physical.entropy,healthy,physical.statistics)

    def pairs(self,slots,p,gram,jet):
        with scope('pair_encoder'):
            idx=self.tables.pair_indices;a=slots[:,idx[:,0]];b=slots[:,idx[:,1]]
            phi,_,_,healthy=G.composite(p,gram,self.tables.pair_u,self.tables.pair_v,jet)
            features=torch.cat((a+b,(a-b).abs(),a*b,phi.to(slots.dtype)),-1)
            encoded=self.pair(features)
            return encoded,healthy&torch.isfinite(features).all()&torch.isfinite(encoded).all()

    def family_chunk(self,family,start,stop,slots,p,gram,rho,jet,count,pairs,q):
        with scope(family+'_encoder'):
            idx=getattr(self.tables,family+'_indices')[start:stop]
            u=getattr(self.tables,family+'_u')[start:stop];v=getattr(self.tables,family+'_v')[start:stop]
            phi,pu,pv,healthy=G.composite(p,gram,u,v,jet)
            if family=='nested':
                a=pairs[:,self.tables.nested_lookup[start:stop]];b=slots[:,idx[:,2]]
                with torch.autocast(p.device.type,enabled=False):
                    ratios=torch.stack((G.mass(pu)/(G.mass(pu+pv)+1),G.mass(pv)/(G.mass(pu+pv)+1)),-1)
                features=torch.cat((a,b,a*b,phi.to(slots.dtype),ratios.to(slots.dtype)),-1)
            else:
                lookup=self.tables.twopair_lookup[start:stop];a=pairs[:,lookup[:,0]];b=pairs[:,lookup[:,1]]
                features=torch.cat((a+b,(a-b).abs(),a*b,phi.to(slots.dtype)),-1)
            embeddings=getattr(self,family)(features)
            stats=self.pools[family].statistics(embeddings,q,log_support(rho,idx,count),105)
            return (*stats[:3],stats[3]&healthy&torch.isfinite(features).all())

    def readout(self,views,z):
        pairs,healthy=self.call(self.pairs,views.slots,views.momenta,views.gram,views.jet)
        pooled=[];probabilities=[]
        for family in ('pair','nested','twopair'):
            q=self.pools[family].queries(z);state=initial(q)
            if family=='pair':
                stats=self.pools[family].statistics(pairs,q,log_support(views.rho,self.tables.pair_indices,views.count),21)
                healthy=healthy&stats[3];state=merge(state,stats)
            else:
                for start in range(0,105,self.chunk):
                    stats=self.call(partial(self.family_chunk,family,start,min(start+self.chunk,105)),
                        views.slots,views.momenta,views.gram,views.rho,views.jet,views.count,pairs,q)
                    healthy=healthy&stats[3];state=merge(state,stats)
            g,prob=finish(state);pooled.append(g);probabilities.append(prob)
        return torch.stack(pooled,1),torch.stack(probabilities,1),healthy

    def fuse(self,views,z,g,probability):
        dtype=neural_dtype(z)
        with scope('fusion'),torch.autocast(z.device.type,enabled=False):
            foreground=views.slots[:,1:].to(dtype)
            scales=torch.stack((G.pt(views.jet).log1p(),G.mass(views.jet).log1p(),views.jet[:,3].log1p()),-1)
            bg_share=views.momenta[:,0,3]/(views.jet[:,3]+1)
            features=torch.cat((z.to(dtype),foreground.mean(1),foreground.square().mean(1),views.slots[:,0].to(dtype),
                g.to(dtype).flatten(1),probability.to(dtype).flatten(1),scales.to(dtype),
                bg_share.to(dtype)[:,None],views.entropy.to(dtype)[:,None]),-1)
            if features.shape[-1]!=715:raise ValueError('Fusion feature order/width changed')
            observe('fusion_features',features)
        hidden=F.gelu(self.hidden(features))
        with torch.autocast(z.device.type,enabled=False):
            correction=self.output(hidden.to(dtype));correction=correction-correction.mean(-1,keepdim=True)
            observe('correction',correction)
        return correction,torch.isfinite(features).all()&torch.isfinite(correction).all()

    def forward_details(self,hidden,z,p,valid):
        views=self.call(self.views,hidden,z,p,valid)
        g,probability,healthy=self.readout(views,z)
        correction,h=self.fuse(views,z,g,probability)
        return correction,(views,g,probability,views.healthy&healthy&h)

    def forward(self,hidden,z,p,valid):return self.forward_details(hidden,z,p,valid)[0]
