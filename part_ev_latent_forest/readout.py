"""Exact selected dependence summaries, not arbitrary per-forest reasoning."""
import math
import torch
from .observations import typed


def summaries(p,e,k,u,logdet_t,q,w,v,f,valid,*,joint_indices=None,joint_weights=None):
    n=valid.sum(-1).double();v=torch.where(valid[...,None],v,0.).double();f=torch.where(valid[...,None],f,0.).double()
    m=p.sum(-1);trace2=k.square().sum((-1,-2));variance=m-trace2;distinct=m.square()-trace2
    pair=valid[:,:,None]&valid[:,None,:]&~torch.eye(valid.shape[1],device=valid.device,dtype=torch.bool)[None]
    joint=torch.where(pair,p[:,:,None]*p[:,None,:]-k.square(),0.)
    # Fixed forbidden edges use 0 log 0 = 0; no derivative at that support boundary.
    safe_w=torch.where(w>0,w,torch.ones_like(w))
    edge_ids=torch.triu_indices(valid.shape[1],valid.shape[1],1,device=w.device)
    edge_entropy=(e[:,edge_ids[0],edge_ids[1]]*safe_w[:,edge_ids[0],edge_ids[1]].log()).sum(-1)
    entropy=logdet_t+((1-p)*torch.where(valid,q.log(),0.)).sum(-1)-edge_entropy
    hmax=(n-1)*(n+1).log();safe_h=torch.where(n>1,hmax,torch.ones_like(hmax))
    degree=e.sum(-1);root=u@v
    local=(p[...,None]*v+e@v)/(1+p+degree)[...,None]
    nodes=torch.cat((v,root,local,p[...,None],(degree/(1+degree))[...,None]),-1)
    nodes=torch.where(valid[...,None],nodes,0.)
    moment=f.transpose(-1,-2)@joint@f/(distinct+1)[:,None,None]
    ids=torch.triu_indices(16,16,device=f.device) if joint_indices is None else joint_indices
    if joint_weights is None:
        weights=torch.full((136,),math.sqrt(2.),dtype=f.dtype,device=f.device)
        weights=torch.where(ids[0]==ids[1],torch.ones_like(weights),weights)
    else:weights=joint_weights
    upper=moment[:,ids[0],ids[1]]*weights
    effective=m.square()/p.square().sum(-1)
    scalars=torch.stack(((n+1).log()/math.log(129),m/n,variance/n,
        torch.where(n>1,entropy/safe_h,0.),distinct/(distinct+1),effective/n),-1)
    typed('messages',nodes);typed('joint',joint);typed('joint_features',moment);typed('statistics',scalars)
    return dict(nodes=nodes,upper=upper,scalars=scalars,joint=joint,m=m,variance=variance,
                distinct=distinct,entropy=entropy,hmax=hmax,moment=moment,effective=effective,
                root_message=root,local_message=local)


def pool(encoded,p,valid):
    with torch.autocast(encoded.device.type,enabled=False):
        g=torch.where(valid[...,None],encoded,0.).double();n=valid.sum(-1).double()
        value=torch.cat((g.sum(1)/n[:,None],(p[...,None]*g).sum(1)/p.sum(-1)[:,None]),-1)
        return typed('pool',value)
