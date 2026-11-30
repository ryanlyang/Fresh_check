"""Predefined follow-up component. NOT an admitted arm or automatic third run.

Requires a separately reviewed campaign/benchmark before any training. It has
83 more parameters, not matched FLOPs. No structured encoder/table survives.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .head import DecayHead
from .slots import norm
from .pooling import log_support,initial,merge,finish

class GenericSlotEncoder(nn.Module):
    def __init__(self):
        super().__init__();self.input=nn.Linear(264,105);self.output=nn.Linear(105,64);self.norm=nn.LayerNorm(64,eps=1e-5)
        nn.init.xavier_uniform_(self.input.weight);nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.input.bias);nn.init.zeros_(self.output.bias)
    def forward(self,x):return norm(self.norm,self.output(F.gelu(self.input(x))).to(x.dtype))

class GroupingOnlyHead(DecayHead):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.pair=GenericSlotEncoder();self.nested=GenericSlotEncoder();self.twopair=GenericSlotEncoder()
        del self.tables
        if sum(p.numel() for p in self.parameters())!=460979:raise ValueError('Grouping-only follow-up count changed')
    def readout(self,views,z):
        # Each view sees one raw264 slot, not pair/composite features. Background
        # still participates in the unchanged physical conservation/fusion route.
        indices=torch.arange(1,8,device=z.device)[:,None]
        lr=log_support(views.rho,indices,views.count);outputs=[];probs=[];healthy=views.healthy
        for family in ('pair','nested','twopair'):
            embedding=getattr(self,family)(views.raw[:,1:]);pool=self.pools[family]
            q=pool.queries(z);stats=pool.statistics(embedding,q,lr,7)
            g,p=finish(merge(initial(q),stats));outputs.append(g);probs.append(p);healthy=healthy&stats[3]
        return torch.stack(outputs,1),torch.stack(probs,1),healthy
