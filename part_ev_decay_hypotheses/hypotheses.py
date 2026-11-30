"""Fixed unordered foreground tables and once-shared family encoders."""
from itertools import combinations
import torch
from torch import nn
from torch.nn import functional as F
from .slots import norm

class Encoder(nn.Module):
    def __init__(self,width):
        super().__init__();self.input=nn.Linear(width,128);self.output=nn.Linear(128,64);self.norm=nn.LayerNorm(64,eps=1e-5)
    def forward(self,x):return norm(self.norm,self.output(F.gelu(self.input(x))).to(x.dtype))

class Tables(nn.Module):
    def __init__(self):
        super().__init__()
        pairs=list(combinations(range(1,8),2));lookup={pair:i for i,pair in enumerate(pairs)}
        nested=[(*pair,c) for pair in pairs for c in range(1,8) if c not in pair]
        two=[]
        for a,b,c,d in combinations(range(1,8),4):two.extend(((a,b,c,d),(a,c,b,d),(a,d,b,c)))
        self.register_buffer('pair_indices',torch.tensor(pairs,dtype=torch.long))
        self.register_buffer('nested_indices',torch.tensor(nested,dtype=torch.long))
        self.register_buffer('twopair_indices',torch.tensor(two,dtype=torch.long))
        self.register_buffer('nested_lookup',torch.tensor([lookup[(a,b)] for a,b,c in nested]))
        self.register_buffer('twopair_lookup',torch.tensor([[lookup[tuple(sorted(r[:2]))],lookup[tuple(sorted(r[2:]))]] for r in two]))
        for family,indices,cut in [('pair',pairs,1),('nested',nested,2),('twopair',two,2)]:
            idx=torch.tensor(indices)
            u=F.one_hot(idx[:,:cut],8).sum(1).double();v=F.one_hot(idx[:,cut:],8).sum(1).double()
            self.register_buffer(family+'_u',u);self.register_buffer(family+'_v',v)
        self.validate()
        self._canonical={k:v.clone() for k,v in self.named_buffers()}

    def _load_from_state_dict(self,state,prefix,*args,**kwargs):
        for name,expected in self._canonical.items():
            value=state.get(prefix+name)
            if value is None or value.dtype!=expected.dtype or not torch.equal(value.cpu(),expected):
                raise ValueError('Fixed hypothesis table changed: '+name)
        return super()._load_from_state_dict(state,prefix,*args,**kwargs)

    def validate(self):
        if [len(getattr(self,f+'_indices')) for f in ('pair','nested','twopair')]!=[21,105,105]:raise ValueError('Hypothesis count changed')
        for family,arity in [('pair',2),('nested',3),('twopair',4)]:
            indices=getattr(self,family+'_indices')
            if not bool(((indices>0)&(indices<8)).all()) or any(len(set(r))!=arity for r in indices.tolist()):
                raise ValueError('Invalid/background/overlapping hypothesis indices')
        pairs=self.pair_indices.tolist()
        for row,index in zip(self.nested_indices.tolist(),self.nested_lookup.tolist()):
            if sorted(row[:2])!=pairs[index]:raise ValueError('Nested lookup changed')
        for row,indices in zip(self.twopair_indices.tolist(),self.twopair_lookup.tolist()):
            if sorted(row[:2])!=pairs[indices[0]] or sorted(row[2:])!=pairs[indices[1]]:raise ValueError('Two-pair lookup changed')
