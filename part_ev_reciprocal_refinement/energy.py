"""Independent literal scalar potentials and nested-autodiff oracle."""
import math
import torch
from torch.nn import functional as F

def potential(x,anchor,bias,valid,P,T,t_raw,q_raw):
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    mask=valid.unsqueeze(-1)
    with torch.autocast(x.device.type,enabled=False):
        state=x.masked_fill(~mask,0).to(dtype);observation=anchor.masked_fill(~mask,0).to(dtype)
        d=state.shape[-1];h,p=P.shape[:2];beta=1/math.sqrt(p);beta_d=1/math.sqrt(d)
        dictionary=T.to(dtype)/(T.to(dtype).pow(2).sum(-1,keepdim=True)/d+1e-5).sqrt()
    projection=F.linear(state,P.reshape(h*p,d))
    with torch.autocast(x.device.type,enabled=False):
        z=projection.to(dtype).view(len(x),x.shape[1],h,p).permute(0,2,1,3)
        u=z/(z.pow(2).sum(-1,keepdim=True)/p+1e-5).sqrt()
        pair=valid.unsqueeze(1).unsqueeze(-1)&valid.unsqueeze(1).unsqueeze(-2)
        score=torch.einsum('bhic,bhjc->bhij',u,u)*beta+torch.where(pair,bias.to(dtype),0)
        off=~torch.eye(x.shape[1],dtype=torch.bool,device=x.device)
        score=score.masked_fill(~(pair&off),-torch.inf)
        row=torch.logsumexp(torch.cat((score.new_zeros((*score.shape[:-1],1)),score),-1),-1)
        pair_energy=row.sum()/(2*beta)
        normalized=state/(state.square().sum(-1,keepdim=True)/d+1e-5).sqrt()
    direction=F.linear(normalized,dictionary)
    with torch.autocast(x.device.type,enabled=False):
        logits=direction.to(dtype)*beta_d
        # A shared rounded linear map is essential for a consistent AMP
        # derivative at zero; this equals beta_d * mu.y in real arithmetic.
        term=torch.logsumexp(logits,-1)-math.log(T.shape[0])-logits.mean(-1)
        attraction=-torch.where(valid,term,0).sum()/beta_d
        kappa=.05+.95*q_raw.to(dtype).sigmoid()
        return pair_energy+attraction+.5*kappa*(state-observation).square().sum()

def scalar_force(x,anchor,bias,valid,P,T,t_raw,q_raw,*,create_graph=True):
    with torch.enable_grad():
        if not x.requires_grad:x=x.detach().clone().requires_grad_()
        energy=potential(x,anchor,bias,valid,P,T,t_raw,q_raw)
        return torch.autograd.grad(energy,x,create_graph=create_graph)[0]

def finite_program(x,anchor,bias,valid,P,T,t_raw,q_raw,*,steps=2):
    for _ in range(steps):
        g=scalar_force(x,anchor,bias,valid,P,T,t_raw,q_raw,create_graph=True)
        dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
        with torch.autocast(x.device.type,enabled=False):x=torch.where(valid[...,None],x-(.5*t_raw.sigmoid())*g.to(dtype),0)
    return x
