"""FP32 sensitive arithmetic (FP64 preserved for independent component tests)."""
import torch
from torch import nn
from torch.nn import functional as F
from .precision import observe

def dtype_of(x):
    return torch.float64 if x.dtype==torch.float64 else torch.float32

class StableNorm(nn.LayerNorm):
    def __init__(self): super().__init__(128,eps=1e-5)
    def forward(self,x):
        with torch.autocast(x.device.type,enabled=False):
            return observe('norm',F.layer_norm(x.to(dtype_of(x)),self.normalized_shape,
                self.weight.to(dtype_of(x)),self.bias.to(dtype_of(x)),self.eps))

def attention(q,k,v,valid):
    """q[B,10,2,8,16], k/v[B,N,8,16]; do not average heads."""
    with torch.autocast(q.device.type,enabled=False):
        dtype=dtype_of(q)
        q,k,v=(t.to(dtype) for t in (q,k,v))
        scores=torch.einsum('bcrhd,bnhd->bcrhn',q,k)/4
        observe('scores',scores)
        probabilities=observe('probabilities',scores.masked_fill(~valid[:,None,None,None,:],-torch.inf).softmax(-1))
        message=torch.einsum('bcrhn,bnhd->bcrhd',probabilities,v).flatten(-2)
        return message,probabilities
