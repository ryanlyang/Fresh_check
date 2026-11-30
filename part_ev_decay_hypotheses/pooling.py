"""Mean-calibrated soft evidence, stable chunks and exactly one null."""
import math
import torch
from torch import nn
from .precision import observe
from .slots import neural_dtype
from .scopes import scope

def log_support(rho,indices,count):
    with torch.autocast(rho.device.type,enabled=False):
        selected=rho[:,indices].double();positive=selected>0
        safe=selected.masked_fill(~positive,1)
        log=safe.log().sum(-1)
        supported=positive.all(-1)&(count[:,None]>=indices.shape[-1])
        observe('log_support',log)
        return log.masked_fill(~supported,-torch.inf)

class FamilyPool(nn.Module):
    def __init__(self):
        super().__init__();self.query=nn.Linear(128,32,bias=False)
        self.key=nn.Linear(64,32,bias=False);self.value=nn.Linear(64,64,bias=False)
        self.offset=nn.Parameter(torch.randn(2,16)*.02)
    def queries(self,z):
        q=self.query(z).reshape(len(z),2,16)
        with torch.autocast(z.device.type,enabled=False):return q.to(neural_dtype(z))+self.offset[None].to(neural_dtype(z))
    def statistics(self,embeddings,q,log_r,nominal):
        dtype=neural_dtype(q)
        with torch.autocast(q.device.type,enabled=False):
            normalized=torch.nn.functional.layer_norm(embeddings.to(dtype),(64,),eps=1e-5)
        key=self.key(normalized).reshape(len(q),-1,2,16);value=self.value(normalized)
        with scope('pool_statistics'),torch.autocast(q.device.type,enabled=False):
            scores=torch.einsum('brd,bmrd->brm',q,key.to(dtype))/4
            logits=scores+log_r.to(dtype)[:,None]-math.log(nominal)
            maximum=torch.maximum(logits.amax(-1),torch.zeros_like(logits[...,0]))
            weights=(logits-maximum[...,None]).exp()
            mass=weights.sum(-1);numerator=torch.einsum('brm,bmd->brd',weights,value.to(dtype))
            healthy=torch.isfinite(scores).all()&torch.isfinite(embeddings).all()&torch.isfinite(value).all()&torch.isfinite(numerator).all()
            observe('pool_scores',scores);observe('pool_statistics',mass)
            return maximum,mass,numerator,healthy

def initial(q):return torch.zeros_like(q[...,0]),torch.ones_like(q[...,0]),torch.zeros((*q.shape[:2],64),device=q.device,dtype=q.dtype),torch.zeros_like(q[...,0])
def merge(old,chunk):
    with torch.autocast(old[0].device.type,enabled=False):
        maximum,mass,numerator,nonnull=old;cm,cs,cn,_=chunk
        new=torch.maximum(maximum,cm);left=(maximum-new).exp();right=(cm-new).exp()
        return new,mass*left+cs*right,numerator*left[...,None]+cn*right[...,None],nonnull*left+cs*right
def finish(state):return state[2]/state[1][...,None],state[3]/state[1]
