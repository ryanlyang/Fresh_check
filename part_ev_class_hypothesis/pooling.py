"""Pure sender-first contractions. No production class/head-expanded pair weights."""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from part_ev_message_study.model import normalize
from .attention import dtype_of
from .precision import observe
from .scopes import scope

@dataclass(frozen=True)
class PairSource:
    pairs: torch.Tensor
    receiver: torch.Tensor
    sender: torch.Tensor
    valid: torch.Tensor

def features(pairs,p,q,pair_valid,edge_weight,value_weight):
    # Mask before norms/linears: head-only arbitrary padding cannot contaminate.
    pairs=pairs.masked_fill(~pair_valid[...,None],0)
    p=p.masked_fill(~pair_valid.any(-1)[...,None],0)
    q=q.masked_fill(~pair_valid.any(-2)[...,None],0)
    edge=observe('source_edge',F.linear(pairs,edge_weight))
    p,q=p[:,:,None],q[:,None]
    r=observe('state_features',F.gelu(normalize(observe('source_pre_norm',edge+p+q+p*q))))
    return observe('pair_value',F.linear(normalize(r),value_weight)).masked_fill(~pair_valid[...,None],0)

def tile(pairs,p,q,valid_i,valid_j,offdiag,a,b,edge_weight,value_weight,*,head_group=2):
    mask=valid_i[:,:,None]&valid_j[:,None,:]&offdiag[None]
    with scope('pair_projection'):values=features(pairs,p,q,mask,edge_weight,value_weight)
    with scope('contraction'),torch.autocast(values.device.type,enabled=False):
        dtype=dtype_of(values)
        values,a,b=values.to(dtype),a.to(dtype),b.to(dtype)
        batch,m,n,d=values.shape
        matrix=values.permute(0,1,3,2).reshape(batch,m*d,n)
        us,zs=[],[]
        for start in range(0,8,head_group):
            stop=min(8,start+head_group);width=stop-start
            # [B,N,C*h]; inverse [B,M,D,C,h] -> [B,C,h,M,D].
            send=b[:,:,start:stop].permute(0,3,1,2).reshape(batch,n,10*width)
            t=torch.bmm(matrix,send).reshape(batch,m,d,10,width).permute(0,3,4,1,2)
            u=(a[:,:,start:stop,:,None]*t).sum(-2)
            support=torch.bmm(mask.to(dtype),send).reshape(batch,m,10,width).permute(0,2,3,1)
            z=(a[:,:,start:stop]*support).sum(-1)
            us.append(u);zs.append(z)
        u,z=torch.cat(us,2),torch.cat(zs,2)
        observe('contraction',u)
        health=torch.isfinite(values).all()&torch.isfinite(u).all()&torch.isfinite(z).all()
        return u,z,health

def pool(source,a,b,edge_weight,value_weight,*,chunk=64,head_group=2,checkpointed=True,zeta=.001):
    if chunk<1 or head_group not in (1,2,8) or zeta<=0: raise ValueError('Invalid readout execution contract')
    n=source.valid.shape[1];u=z=None;healthy=source.valid.any(-1).all()
    healthy=healthy&torch.isfinite(source.receiver.masked_fill(~source.valid[...,None],0)).all()
    healthy=healthy&torch.isfinite(source.sender.masked_fill(~source.valid[...,None],0)).all()
    healthy=healthy&torch.isfinite(source.pairs.masked_fill(~(source.valid[:,:,None]&source.valid[:,None,:])[...,None],0)).all()
    j=torch.arange(n,device=a.device)
    for start in range(0,n,chunk):
        stop=min(start+chunk,n)
        args=(source.pairs[:,start:stop],source.receiver[:,start:stop],source.sender,
            source.valid[:,start:stop],source.valid,
            torch.arange(start,stop,device=a.device)[:,None]!=j[None],
            a[:,:,:,start:stop],b,edge_weight,value_weight)
        def call(*xs): return tile(*xs,head_group=head_group)
        if checkpointed and torch.is_grad_enabled():
            current,mass,ok=checkpoint(call,*args,use_reentrant=False,preserve_rng_state=False)
        else: current,mass,ok=call(*args)
        with scope('merge'):
            u=current if u is None else u+current
            z=mass if z is None else z+mass
        healthy=healthy&ok
    with torch.autocast(a.device.type,enabled=False):
        result=observe('pool',u/(z[...,None]+zeta))
    return result,z,healthy&torch.isfinite(result).all()

def dense_oracle(source,a,b,edge_weight,value_weight,*,zeta=.001):
    """Tiny fixtures only; deliberately independent explicit directed pair sums."""
    if source.valid.shape[1]>17 or len(a)>8: raise ValueError('Dense oracle is for tiny fixtures only')
    n=source.valid.shape[1];mask=source.valid[:,:,None]&source.valid[:,None,:]
    mask=mask&~torch.eye(n,dtype=torch.bool,device=a.device)[None]
    # Independent source equation, no call to production features/tile/pool.
    pair=source.pairs.masked_fill(~mask[...,None],0)
    p=source.receiver.masked_fill(~source.valid[...,None],0)[:,:,None]
    q=source.sender.masked_fill(~source.valid[...,None],0)[:,None]
    def norm(x):
        with torch.autocast(x.device.type,enabled=False):
            return F.layer_norm(x.to(dtype_of(x)),(32,),eps=1e-5)
    r=F.gelu(norm(F.linear(pair,edge_weight)+p+q+p*q))
    value=F.linear(norm(r),value_weight).masked_fill(~mask[...,None],0)
    w=a[:,:,:,:,None]*b[:,:,:,None,:]*mask[:,None,None]
    u=(w[...,None]*value[:,None,None]).sum((-3,-2));z=w.sum((-2,-1))
    return u/(z[...,None]+zeta),z
