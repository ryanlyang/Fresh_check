"""Attached five-step relaxed column coordination, with safe padding gradients."""
import torch
from .checkpointing import pure_checkpoint
from .scopes import scope
from .precision import observe

def transport(scores,log_c,valid,*,iterations=5,tau=1.,epsilon=1.):
    """Pure tensor kernel. Callers must reject empty jets before entering.

    Double inputs retain double for independent gradient tests; deployed inputs
    use FP32. Padded receiver rows are finite placeholders, excluded from every
    column reduction. Invalid columns never reduce an all-minus-infinity slice.
    """
    dtype=torch.float64 if scores.dtype==torch.float64 else torch.float32
    with torch.autocast(scores.device.type,enabled=False):
        s=scores.to(dtype);lc=log_c.to(dtype)
        q=valid[:,None,:,None];k=valid[:,None,None,:]
        with scope('row_center'):
            safe=s.masked_fill(~q,0).masked_fill(~k,-float('inf'))/epsilon
            L=safe-safe.amax(-1,keepdim=True)
            v=torch.zeros_like(lc)
        for index in range(iterations):
            with scope('column_'+str(index)):
                u=-torch.logsumexp(L+v.unsqueeze(-2),-1)
                incoming=(L+u.unsqueeze(-1)).masked_fill(~q,-float('inf'))
                incoming=incoming.masked_fill(~k,0)
                d=torch.logsumexp(incoming,-2).masked_fill(~k.squeeze(-2),0)
                v=((tau/(tau+epsilon))*(lc-d)).masked_fill(~k.squeeze(-2),0)
        with scope('final_normalize'):
            log_t=L+v.unsqueeze(-2)
            log_t=log_t-torch.logsumexp(log_t,-1,keepdim=True)
            t=log_t.exp().masked_fill(~(q&k),0)
            healthy=(torch.isfinite(s.masked_fill(~(q&k),0)).all()
                &torch.isfinite(lc).all()&torch.isfinite(v).all()&torch.isfinite(t).all())
            observe('solver',t)
            return t,healthy

def mix_chunk(scores,p0,log_c,gate,valid):
    t,healthy=transport(scores,log_c,valid)
    with scope('mixture'),torch.autocast(scores.device.type,enabled=False):
        dtype=t.dtype
        mixed=p0.to(dtype)+gate.to(dtype).sigmoid()[None,:,None,None]*(t-p0.to(dtype))
        mixed=torch.where(valid[:,None,:,None],mixed,p0.to(dtype))
        observe('mixture',mixed)
        return mixed,t,healthy

def coordinate(scores,p0,log_c,gate,valid,*,chunk=2,checkpointed=True):
    parts=[];plans=[];health=[]
    for start in range(0,p0.shape[1],chunk):
        args=(scores[:,start:start+chunk],p0[:,start:start+chunk],
            log_c[:,start:start+chunk],gate[start:start+chunk],valid)
        if checkpointed and torch.is_grad_enabled():
            m,t,h=pure_checkpoint(mix_chunk,*args)
        else:m,t,h=mix_chunk(*args)
        parts.append(m);plans.append(t);health.append(h)
    return torch.cat(parts,1).to(p0.dtype).contiguous(),torch.cat(plans,1),torch.stack(health).all()
