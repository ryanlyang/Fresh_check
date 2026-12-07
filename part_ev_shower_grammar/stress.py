"""Explicit pathological fixtures. Manual comb is diagnostic, never production."""
import torch
from .geometry import describe
from .packing import pack

def comb(raw,mask):
    n=len(raw);T=2*n-1;leaves=[i for i in range(n) if mask[i]]
    if not leaves:raise ValueError('Empty comb fixture')
    vectors=[list(v) if mask[i] else [0.]*4 for i,v in enumerate(raw)]+[[0.]*4 for _ in range(n-1)]
    parent=[-1]*T;children=[[] for _ in range(T)];members=[[i] if mask[i] else [] for i in range(n)]+[[] for _ in range(n-1)]
    current=leaves[0]
    for p,c in enumerate(leaves[1:],n):
        children[p]=[current,c];parent[current]=parent[c]=p
        members[p]=sorted(members[current]+members[c],key=lambda j:(raw[j][3],*raw[j][:3],j))
        vectors[p]=[sum(raw[j][d] for j in members[p]) for d in range(4)];current=p
    return describe(vectors,list(map(bool,mask)),children,parent,members,current)

class CombProbeBackend:
    """Still measures compiled geometry; replaces only diagnostic scaffold topology."""
    def __init__(self,native,mixed=False):self.native=native;self.mixed=mixed
    def build(self,vectors,mask):
        packed=self.native.build(vectors,mask);scaffolds=packed.scaffolds
        for j in range(1 if self.mixed else len(scaffolds)):
            c=comb(vectors[j].tolist(),mask[j].tolist());c.counters=getattr(scaffolds[j],'counters',{});scaffolds[j]=c
        return pack(scaffolds)

def fixed(kind,events=512):
    from .runtime import fixed_batch
    batch=fixed_batch(events,128)
    if kind=='tie':
        v=batch[0]['pf_vectors'];v.zero_();v[:,0]=1.;v[:,3]=2.
    return batch
