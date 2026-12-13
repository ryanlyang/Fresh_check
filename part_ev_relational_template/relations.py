"""Shared dense spatial/semantic matrices and exact tracking polynomials."""
import torch
from .observations import typed

def make_relation_operators(x,features,valid):
    with torch.autocast(x.device.type,enabled=False),torch.profiler.record_function('relational.relations'):
        f=torch.where(valid[...,None],features,0.).double()
        z=torch.where(valid[...,None],x,0.).double()
        eta,phi=f[...,15],f[...,16]
        distance=(eta[:,:,None]-eta[:,None,:]).square()+4*((phi[:,:,None]-phi[:,None,:])/2).sin().square()
        spatial=distance/(.16+distance)
        semantic=(1-z@z.transpose(-1,-2))/2
        n=x.shape[1]
        pairs=valid[:,:,None]&valid[:,None,:]&~torch.eye(n,device=x.device,dtype=torch.bool)[None]
        dense=torch.stack([torch.where(pairs,(r+r.transpose(-1,-2))/2,0.) for r in (spatial,semantic)],1)
        tracks=f[...,[11,13]].transpose(1,2)
        powers=torch.stack([valid[:,None,:].expand_as(tracks).double()]+[tracks.pow(i) for i in range(1,5)],2)
        tracking_range=(tracks.amax(-1)-tracks.amin(-1)).square()/4
        if not bool(torch.isfinite(dense).all()&torch.isfinite(powers).all()&(dense>=-2e-5).all()
                &(dense<=1+2e-5).all()&(tracking_range<=1+2e-5).all()):
            raise FloatingPointError('Observed relation descriptor bounds failed')
        typed('relations',dense);typed('powers',powers)
        return dense,dense.square(),powers

def apply_relation(p,dense,powers,channel,*,squared=False):
    """p [B,C,N,J]; no per-class dense relation bank."""
    if channel in (0,3):
        with torch.profiler.record_function('relational.dense'):
            r=dense[:,0 if channel==0 else 1]
            flat=p.permute(0,2,1,3).flatten(2)
            return (r@flat).reshape(p.shape[0],p.shape[2],p.shape[1],p.shape[3]).permute(0,2,1,3)
    with torch.profiler.record_function('relational.polynomial'):
        d=powers[:,channel-1]
        def moment(k):return torch.einsum('bn,bcnj->bcj',d[:,k],p)[:,:,None,:]
        def left(k):return d[:,k][:,None,:,None]
        if not squared:return (left(2)*moment(0)+left(0)*moment(2)-2*left(1)*moment(1))/4
        return (left(4)*moment(0)+left(0)*moment(4)-4*left(3)*moment(1)-4*left(1)*moment(3)+6*left(2)*moment(2))/16

def template_moments(edge_logits):
    with torch.autocast(edge_logits.device.type,enabled=False):
        # Fixed indexing is rebuilt on device, never learned or graph-cached.
        idx=torch.triu_indices(8,8,device=edge_logits.device)
        lookup=torch.zeros(8,8,device=edge_logits.device,dtype=torch.long)
        lookup[idx[0],idx[1]]=torch.arange(36,device=edge_logits.device)
        lookup[idx[1],idx[0]]=torch.arange(36,device=edge_logits.device)
        tau=edge_logits.double().sigmoid()[:,lookup].permute(0,3,1,2)
        beta=torch.nn.functional.pad(tau,(1,0,1,0),value=.5)
        nu=torch.nn.functional.pad(tau.square(),(1,0,1,0),value=1/3)
        typed('moments',beta)
        return beta,nu
