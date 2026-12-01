"""Independent FP64 scalar loops, not the deployed flattened head GEMM."""
import math
import torch

def normalize(x,epsilon=1e-6):
    # FP64 fixtures are bounded so the direct vector norm is independently safe.
    return x/torch.linalg.vector_norm(x,dim=-1,keepdim=True).clamp_min(epsilon)

def logits(z,p,b,a):
    u=normalize(z);v=normalize(p);scale=1+63*a.sigmoid();rows=[]
    for event in u:
        classes=[]
        for c,bank in enumerate(v):
            scores=torch.stack([sum(event[d]*prototype[d] for d in range(len(event)))*scale for prototype in bank])
            maximum=scores.max()
            classes.append(maximum+(scores-maximum).exp().sum().log()-math.log(len(bank))+b[c])
        rows.append(torch.stack(classes))
    return torch.stack(rows)
