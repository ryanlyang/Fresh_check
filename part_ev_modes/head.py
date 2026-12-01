"""Guarded cosine mixture: all forty modes, one ten-class CE, no auxiliary loss."""
import hashlib
import math
import torch
from torch import nn
from .precision import observe
from .observations import record,INTERVENTION
from .scopes import scope

EPSILON=1e-6

def direction(x,epsilon=EPSILON):
    """Attached max-rescaled x/max(||x||,eps), including finite zero backward."""
    a=x.abs().amax(-1,keepdim=True).clamp_min(epsilon)
    t=x/a;q=t.square().sum(-1,keepdim=True);floor=(epsilon/a).square()
    radius=q.maximum(floor).sqrt()
    return t/radius,q<=floor,a.log()+radius.log()

def initialize(seed=101):
    banks=[];seeds=[];errors=[]
    for c in range(10):
        key=f'{seed}:four-mode-cosine-v1:{c}'.encode()
        semantic=int.from_bytes(hashlib.sha256(key).digest()[:8],'big')%(2**63-1)
        generator=torch.Generator(device='cpu').manual_seed(semantic)
        q,r=torch.linalg.qr(torch.randn(128,4,dtype=torch.float64,generator=generator),mode='reduced')
        diagonal=r.diagonal()
        if (not torch.isfinite(q).all() or not torch.isfinite(r).all()
                or not (diagonal.abs()>1e-8).all()):raise ValueError('Degenerate QR initialization')
        q=q*diagonal.sign()[None];gram=q.T@q
        error=float((gram-torch.eye(4,dtype=torch.float64)).abs().max())
        bank=q.T.float().contiguous()
        if error>=1e-10 or (bank@bank.T-torch.eye(4)).abs().max()>=1e-6:raise ValueError('Invalid initial Gram matrix')
        banks.append(bank);seeds.append(semantic);errors.append(error)
    bank=torch.stack(banks)
    return bank,dict(protocol='four-mode-cosine-v1_cpu_fp64_signed_reduced_qr',semantic_seeds=seeds,
        sha256=hashlib.sha256(bank.numpy().tobytes()).hexdigest(),fp64_gram_errors=errors)

def score(features,prototypes,bias,raw_scale):
    """FP32 deployment / FP64 component arithmetic; no metadata or labels."""
    with scope('normalization'):
        u,guard,_=direction(features);v,pguard,log_radius=direction(prototypes)
        observe('features',features);observe('feature_norm',u);observe('prototype_norm',v)
    with scope('similarities'):
        similarities=observe('similarities',(u@v.flatten(0,1).T).reshape(len(u),*v.shape[:2]))
    with scope('aggregation'):
        scale=observe('scale',1+63*raw_scale.sigmoid())
        scores=observe('scores',scale*similarities)
        aggregated=observe('logmeanexp',scores.logsumexp(-1)-math.log(v.shape[1]))
        logits=observe('logits',aggregated+bias)
        healthy=(torch.isfinite(features).all()&torch.isfinite(prototypes).all()&~pguard.any()
            &torch.isfinite(raw_scale).all()&torch.isfinite(bias).all())
        record(scores,v,raw_scale,scale,bias,guard,log_radius)
        return torch.where(healthy,logits,torch.full_like(logits,float('nan')))

class MultiModeHead(nn.Module):
    def __init__(self,seed=101,*,modes=4):
        super().__init__()
        if modes not in (1,4):raise ValueError('Only four-mode production / single-mode component control')
        bank,self.initialization=initialize(seed)
        self.prototypes=nn.Parameter(bank[:,:modes].clone())
        self.class_bias=nn.Parameter(torch.zeros(10))
        self.raw_scale=nn.Parameter(torch.tensor(math.log(15/48)))

    def forward(self,z):
        if z.ndim!=2 or z.shape[1]!=128:raise ValueError('Original [B,128] class vector required')
        with torch.autocast(z.device.type,enabled=False):
            # FP64 is reserved for explicit component oracles. Actual models
            # have FP32 masters and never deploy a double-precision head.
            dtype=torch.float64 if self.prototypes.dtype==torch.float64 else torch.float32
            prototypes=self.prototypes
            mode=INTERVENTION.get()
            if mode=='collapse_first':prototypes=prototypes[:,:1].expand_as(prototypes)
            if mode=='mean_direction':prototypes=prototypes.mean(1,keepdim=True).expand_as(prototypes)
            raw=self.raw_scale
            if mode=='half_scale':
                target=((1+63*raw.sigmoid())/2-1)/63
                raw=target.clamp(1e-6,1-1e-6).logit()
            return score(z.to(dtype),prototypes,self.class_bias,raw)

    def healthy(self):
        _,guard,_=direction(self.prototypes)
        return (~guard.any()&torch.isfinite(self.prototypes).all()&torch.isfinite(self.raw_scale).all()
            &torch.isfinite(self.class_bias).all())
