"""Small independent references, not deployed approximation paths."""
import math
import torch
from torch.nn import functional as F

def physics(p):
    """Independent scalar-friendly physical definitions, differentiable at zero."""
    root=lambda x:x.clamp_min(0)/(torch.sqrt(x.clamp_min(0)+1e-6)+.001)
    m=root(p[...,3]**2-(p[...,:3]**2).sum(-1));pt=root((p[...,:2]**2).sum(-1))
    y=((p[...,3]+p[...,2]).clamp_min(0).add(.001).log()-(p[...,3]-p[...,2]).clamp_min(0).add(.001).log())/2
    return m,pt,y
def angular(p,q):
    cosine=(p[...,:2]*q[...,:2]).sum(-1)/torch.sqrt(((p[...,:2]**2).sum(-1)+1e-6)*((q[...,:2]**2).sum(-1)+1e-6))
    return (physics(p)[2]-physics(q)[2])**2+2*(1-cosine.clamp(-1,1))
def affine_norm(module,x):
    mean=x.mean(-1,keepdim=True);variance=(x-mean).square().mean(-1,keepdim=True)
    return (x-mean)/torch.sqrt(variance+1e-5)*module.weight+module.bias

def slot_core(core,hidden,z,p,valid):
    # No calls to SlotCore, production locality/GRU/norm helpers, or membership.
    x=hidden.masked_fill(~valid[...,None],0);x=affine_norm(core.input_norm,x)
    k=F.linear(x,core.key.weight);value=F.linear(x,core.value.weight)
    state=z[:,None]+core.seeds[None];a=None
    safe_p=p.double().masked_fill(~valid[...,None],0)
    jet=safe_p.sum(1)
    radius=(physics(safe_p)[1]*angular(safe_p,jet[:,None])).sum(-1)/(physics(safe_p)[1].sum(-1)+.001)
    radius=radius.clamp_min(.05**2)
    for t in range(3):
        q=F.linear(affine_norm(core.slot_norm,state),core.query.weight)
        score=(k[:,:,None]*q[:,None]).sum(-1)/(128**.5)
        if t:
            row=a.double().sum(-1,keepdim=True)
            normalized=a.double()/torch.where(valid[...,None],row,torch.ones_like(row))
            previous=(normalized[...,None]*safe_p[:,:,None]).sum(1)
            d=angular(safe_p[:,:,None],previous[:,None])/(2*radius[:,None,None])
            score=torch.cat((score[:,:,:1],score[:,:,1:]-.5*d[:,:,1:].log1p().to(score.dtype)),-1)
        a=score.softmax(-1).masked_fill(~valid[...,None],0)
        update=(a[...,None]*value[:,:,None]).sum(1)/(a.sum(1)[...,None]+1e-6)
        gi=F.linear(update,core.gru.weight_ih,core.gru.bias_ih);gh=F.linear(state,core.gru.weight_hh,core.gru.bias_hh)
        ir,iz,inew=gi.chunk(3,-1);hr,hz,hnew=gh.chunk(3,-1)
        reset=(ir+hr).sigmoid();gate=(iz+hz).sigmoid();new=(inew+reset*hnew).tanh()
        state=(1-gate)*new+gate*state
        f=F.linear(F.gelu(F.linear(affine_norm(core.ffn_norm,state),core.fc1.weight,core.fc1.bias)),core.fc2.weight,core.fc2.bias)
        state=state+f
    return state,a

def dense_pool(pool,embeddings,z,log_r,nominal):
    """Independent single softmax with an explicit null, no streaming helpers."""
    dtype=torch.float64 if z.dtype==torch.float64 else torch.float32
    q=pool.query(z).reshape(len(z),2,16).to(dtype)+pool.offset.to(dtype)
    with torch.autocast(z.device.type,enabled=False):normalized=F.layer_norm(embeddings.to(dtype),(64,),eps=1e-5)
    key=pool.key(normalized).reshape(len(z),-1,2,16);value=pool.value(normalized)
    with torch.autocast(z.device.type,enabled=False):
        score=torch.einsum('brd,bmrd->brm',q,key.to(dtype))/4+log_r.to(dtype)[:,None]-math.log(nominal)
        alpha=torch.cat((torch.zeros_like(score[...,:1]),score),-1).softmax(-1)[...,1:]
        return torch.einsum('brm,bmd->brd',alpha,value.to(dtype)),alpha.sum(-1)

def dense_readout(head,views,z):
    """Unchunked all-candidate reference assembly; tested physical primitives."""
    from . import geometry as G
    pairs,_=head.pairs(views.slots,views.momenta,views.gram,views.jet)
    embeddings={'pair':pairs};rho=views.rho
    for family in ('nested','twopair'):
        idx=getattr(head.tables,family+'_indices')
        d,pu,pv,_=G.composite(views.momenta,views.gram,getattr(head.tables,family+'_u'),getattr(head.tables,family+'_v'),views.jet)
        if family=='nested':
            a=pairs[:,head.tables.nested_lookup];b=views.slots[:,idx[:,2]]
            ratios=torch.stack((G.mass(pu)/(G.mass(pu+pv)+1),G.mass(pv)/(G.mass(pu+pv)+1)),-1)
            x=torch.cat((a,b,a*b,d.to(a.dtype),ratios.to(a.dtype)),-1)
        else:
            lookup=head.tables.twopair_lookup;a=pairs[:,lookup[:,0]];b=pairs[:,lookup[:,1]]
            x=torch.cat((a+b,(a-b).abs(),a*b,d.to(a.dtype)),-1)
        embeddings[family]=getattr(head,family)(x)
    outputs=[];probs=[]
    for family in ('pair','nested','twopair'):
        indices=getattr(head.tables,family+'_indices');selected=rho[:,indices]
        safe=selected.masked_fill(selected==0,1)
        lr=safe.log().sum(-1).masked_fill((selected==0).any(-1)|(views.count[:,None]<indices.shape[-1]),-torch.inf)
        g,p=dense_pool(head.pools[family],embeddings[family],z,lr,len(indices))
        outputs.append(g);probs.append(p)
    return torch.stack(outputs,1),torch.stack(probs,1),torch.isfinite(pairs).all()
