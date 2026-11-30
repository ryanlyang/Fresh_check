"""Independent positive-domain FP64 oracle; never used by deployed transport."""
import torch
from torch.nn import functional as F

def positive(scores,log_c,valid,*,iterations=5,tau=1.,epsilon=1.):
    batches=[]
    for b in range(len(valid)):
        idx=valid[b].nonzero().flatten();heads=[]
        for h in range(scores.shape[1]):
            s=scores[b,h][idx][:,idx]/epsilon
            K=(s-s.amax(-1,keepdim=True)).exp()
            capacity=log_c[b,h,idx].exp();scale=torch.ones_like(capacity)
            for _ in range(iterations):
                left=1/(K@scale)
                scale=(capacity/(K.T@left)).pow(tau/(tau+epsilon))
            t=K*scale[None];t=t/t.sum(-1,keepdim=True)
            full=torch.zeros_like(scores[b,h]).index_put((idx[:,None],idx[None,:]),t)
            heads.append(full)
        batches.append(torch.stack(heads))
    return torch.stack(batches)

def dense_mix(scores,p0,log_c,gate,valid):
    # Direct unchunked log implementation, structurally independent of kernel.
    dtype=torch.float64 if scores.dtype==torch.float64 else torch.float32
    with torch.autocast(scores.device.type,enabled=False):
        batches=[]
        for b in range(len(valid)):
            idx=valid[b].nonzero().flatten();heads=[]
            for h in range(scores.shape[1]):
                x=scores[b,h].to(dtype)[idx][:,idx];x=x-x.max(-1,keepdim=True).values
                v=torch.zeros(len(idx),device=x.device,dtype=dtype)
                for _ in range(5):
                    row=torch.logsumexp(x+v[None],-1)
                    column=torch.logsumexp(x-row[:,None],0)
                    v=.5*(log_c[b,h,idx].to(dtype)-column)
                t=F.softmax(x+v[None],-1)
                full=torch.zeros_like(scores[b,h],dtype=dtype).index_put((idx[:,None],idx[None,:]),t)
                heads.append(full)
            batches.append(torch.stack(heads))
        t=torch.stack(batches)
        mixed=p0.to(dtype)+gate.sigmoid().to(dtype)[None,:,None,None]*(t-p0.to(dtype))
        mixed=torch.where(valid[:,None,:,None],mixed,p0.to(dtype)).to(p0.dtype).contiguous()
        return mixed,t,torch.isfinite(t).all()

def budget_formula(network,query,valid):
    """Independent population-variance LN, context, two linears and capacities."""
    x=query.transpose(0,1).masked_fill(~valid[...,None],0)
    mean=x.mean(-1,keepdim=True);variance=(x-mean).square().mean(-1,keepdim=True)
    state=((x-mean)/(variance+1e-5).sqrt()).masked_fill(~valid[...,None],0)
    count=valid.sum(-1).to(query.dtype)
    context=state.sum(1)/count[:,None]
    features=torch.cat((state,context[:,None].expand_as(state)),-1)
    z=F.linear(F.gelu(F.linear(features,network.input.weight,network.input.bias)),network.output.weight)
    pi=z.transpose(1,2).masked_fill(~valid[:,None],-torch.inf).softmax(-1)
    return (.05+.95*count[:,None,None]*pi).log().masked_fill(~valid[:,None],0)
