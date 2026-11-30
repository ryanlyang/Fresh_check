"""Pure per-particle attention over three completed native-update groups."""
import hashlib
import math
from contextlib import contextmanager
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .scopes import scope
from . import observations as O

def reduction_dtype(x):
    return torch.float64 if x.dtype==torch.float64 else torch.float32

@contextmanager
def isolated(seed):
    value=int.from_bytes(hashlib.sha256(f'{seed}:selective-delta-depth-routing-v1'.encode()).digest()[:8],'little')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(value&((1<<63)-1))
        yield

def native_change(actual_input,output,valid):
    """Mask endpoints BEFORE subtraction; keep both gradients and input rounding."""
    if actual_input.shape!=output.shape or actual_input.shape[:2]!=(valid.shape[1],valid.shape[0]):
        raise ValueError('Native input/output/mask layout differs')
    with torch.autocast(output.device.type,enabled=False):
        dtype=reduction_dtype(output)
        a=actual_input.transpose(0,1).masked_fill(~valid[...,None],0).to(dtype)
        b=output.transpose(0,1).masked_fill(~valid[...,None],0).to(dtype)
        return b-a

class SourceEntry(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor

class StableNorm(nn.LayerNorm):
    def __init__(self,affine=True):
        super().__init__(128,eps=1e-5,elementwise_affine=affine)
    def forward(self,x):
        from .precision import observe
        with torch.autocast(x.device.type,enabled=False):
            return observe('norm',F.layer_norm(x.to(reduction_dtype(x)),(128,),self.weight,self.bias,self.eps))

class SourceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=StableNorm(False)
        self.key=nn.Linear(128,64,bias=False)
        self.value=nn.Linear(128,128,bias=False)
    def forward(self,delta,valid):
        from .precision import observe
        safe=delta.masked_fill(~valid[...,None],0)
        k=self.key(self.norm(safe)).reshape(*safe.shape[:2],4,16)
        v=self.value(safe).reshape(*safe.shape[:2],4,32)
        observe('keys',k);observe('values',v)
        healthy=torch.isfinite(safe).all()&torch.isfinite(k).all()&torch.isfinite(v).all()
        return k,v,healthy

class Consumer(nn.Module):
    def __init__(self,groups):
        super().__init__()
        if groups not in (1,2,3):raise ValueError('One to three completed groups required')
        self.groups=groups
        self.norm=StableNorm()
        self.query=nn.Linear(128,64,bias=False)
        self.output=nn.Linear(128,128,bias=False)
        self.priors=nn.Parameter(torch.full((4,groups),-math.log(groups)))
    def details(self,current,valid,identities,*sources,intervention=None):
        from .precision import observe
        if len(sources)!=2*self.groups:raise ValueError('Wrong causal depth bank')
        safe=current.masked_fill(~valid[...,None],0)
        q=self.query(self.norm(safe)).reshape(*safe.shape[:2],4,16)
        observe('queries',q)
        with torch.autocast(current.device.type,enabled=False):
            dtype=reduction_dtype(current);q=q.to(dtype)
            scores=[torch.zeros_like(q[...,0])];values=[]
            healthy=torch.isfinite(safe).all()&torch.isfinite(q).all()
            for g in range(self.groups):
                k=sources[2*g].masked_fill(~valid[...,None,None],0).to(dtype)
                v=sources[2*g+1].masked_fill(~valid[...,None,None],0).to(dtype)
                identity=identities[self.groups-1-g if intervention=='swap_identities' else g].to(dtype)
                s=(q*(k+identity)).sum(-1)/4+self.priors[:,g]
                scores.append(s);values.append(v)
                healthy=healthy&torch.isfinite(k).all()&torch.isfinite(v).all()&torch.isfinite(s).all()
            scores=observe('scores',torch.stack(scores,-1))
            if intervention=='null':scores=scores.clone();scores[...,1:]=-torch.inf
            elif intervention=='static':
                scores=torch.cat((torch.zeros_like(scores[...,:1]),
                    self.priors[None,None].expand(*safe.shape[:2],-1,-1)),-1)
            elif intervention=='drop_first':scores=scores.clone();scores[...,1]=-torch.inf
            elif intervention not in (None,'zero_first_value','swap_identities'):
                raise ValueError('Unknown diagnostic intervention')
            weights=observe('probabilities',scores.softmax(-1))
            mixture=torch.zeros_like(values[0])
            for g,v in enumerate(values):
                if not (g==0 and intervention=='zero_first_value'):mixture=mixture+weights[...,g+1,None]*v
            mixture=observe('mixture',mixture.reshape(*safe.shape))
            correction=observe('correction',self.output(mixture).masked_fill(~valid[...,None],0))
            summed=observe('residual',current.to(dtype)+correction)
            routed=observe('native_hidden',summed.to(current.dtype))
            healthy=healthy&torch.isfinite(mixture).all()&torch.isfinite(correction).all()
            healthy=healthy&torch.isfinite(routed.masked_fill(~valid[...,None],0)).all()
        return routed,healthy,weights,correction
    def forward(self,current,valid,identities,*sources):
        routed,health,_,_=self.details(current,valid,identities,*sources)
        return routed,health

class DepthRouting(nn.Module):
    def __init__(self,seed=101):
        super().__init__()
        with isolated(seed):
            self.source=SourceEncoder()
            self.identities=nn.Parameter(torch.empty(3,4,16))
            self.consumers=nn.ModuleList(Consumer(j) for j in (1,1,2,2,3,3))
            for m in self.modules():
                if isinstance(m,nn.Linear):nn.init.xavier_uniform_(m.weight)
            nn.init.normal_(self.identities,std=.02)
            for c in self.consumers:nn.init.zeros_(c.output.weight)

    def encode(self,delta,group,valid,*,checkpointed=True):
        if not 0<=group<3:raise ValueError('No unused fourth source')
        with scope('source_'+str(group+1)):
            # Diagnostics are OUTSIDE pure recomputation and never retain live tensors.
            O.source(group+1,delta,valid)
            args=(delta,valid)
            if self.training and torch.is_grad_enabled() and checkpointed:
                k,v,health=checkpoint(self.source,*args,use_reentrant=False,preserve_rng_state=False)
            else:k,v,health=self.source(*args)
            return SourceEntry(k,v),health

    def route(self,site,current,valid,bank,*,checkpointed=True):
        if site not in range(3,9) or len(bank)!=(site-1)//2:
            raise ValueError('Consumer sees future/partial/missing depth group')
        module=self.consumers[site-3]
        args=(current.transpose(0,1),valid,self.identities,
              *(t for entry in bank for t in entry))
        with scope('consumer_'+str(site)):
            mode=O.INTERVENTION.get()
            if mode is not None and self.training:raise ValueError('Interventions are eval diagnostics only')
            if O.SUMMARY.get() is not None or mode is not None:
                # Explicit opt-in diagnostics, outside checkpoint recomputation.
                routed,health,p,c=module.details(*args,intervention=mode)
                O.consumer(site,args[0],routed,c,p,valid)
            elif self.training and torch.is_grad_enabled() and checkpointed:
                routed,health=checkpoint(module,*args,use_reentrant=False,preserve_rng_state=False)
            else:routed,health=module(*args)
        from .precision import hidden
        hidden(args[0],routed)
        return routed.transpose(0,1),health
