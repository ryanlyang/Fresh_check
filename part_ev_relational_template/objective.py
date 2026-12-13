"""Complete self-excluded quadratic, with actual finite row/column masses."""
from dataclasses import dataclass
import torch
from .relations import apply_relation
from .observations import typed

@dataclass
class RelationResult:
    energy: torch.Tensor
    gradient: torch.Tensor
    w: tuple
    channel_energy: torch.Tensor
    support: torch.Tensor
    h: torch.Tensor

def relation_terms(p,relations,beta,nu,a,valid):
    with torch.autocast(p.device.type,enabled=False):
        p=torch.where(valid[:,None,:,None],p,0.).double()
        a=torch.where(valid,a,0.).double();beta=beta.double();nu=nu.double()
        dense,squares,powers=relations
        dense=dense.double();squares=squares.double();powers=powers.double()
        u=p.sum(-1);v=p.sum(-2)
        sa=a.sum(-1).square()-a.square().sum(-1);h=sa+1/16
        support=v*u.sum(-1)[...,None]-(p*u[...,None]).sum(-2)
        singleton=(valid.sum(-1)==1)[:,None,None,None]
        ws=[];energies=[]
        for r in range(4):
            rp=apply_relation(p,dense,powers,r)
            r2u=apply_relation(u[...,None],squares,powers,r,squared=True)
            w=r2u-2*(rp@beta[:,r])+torch.einsum('ckl,bcl->bck',nu[:,r],v)[:,:,None,:]-p@nu[:,r]
            w=torch.where(valid[:,None,:,None]&~singleton,w,0.)
            ws.append(w);energies.append((p*w).sum((-1,-2))/(4*h[:,None]))
        channel=torch.stack(energies,-1)
        gradient=2*sum(ws)/(4*h[:,None,None,None])
        typed('quadratic',channel);typed('relation_gradient',gradient)
        return RelationResult(channel.sum(-1),gradient,tuple(ws),channel,support,h)

def generalized_kl(p,logp,q,logq,valid):
    # Objectives describe the actual rounded positive plans. Re-evaluate their
    # logarithms in the declared FP64 reduction scope: a stored FP32 log state
    # is not exactly log(exp_fp32(state)), and can falsely make KL negative.
    # This stays attached through P/Q and the complete finite solver.
    lp=torch.where(valid[:,None,:,None],p.double(),1.).log()
    lq=torch.where(valid[:,None,:,None],q.double(),1.).log()
    return (p.double()*(lp-lq)-p.double()+q.double()).sum((-1,-2))

def objective(p,logp,cost,a,b,valid,relation):
    base=a.double()[:,None,:,None]*b.double()[:,:,None,:]
    logbase=torch.where(valid,a,torch.ones_like(a)).double().log()[:,None,:,None]+b.double().log()[:,:,None,:]
    return (p.double()*cost.double()).sum((-1,-2))+relation.energy+.25*generalized_kl(p,logp,base,logbase,valid)
