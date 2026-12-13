"""Deterministic disposable fixtures; never production initialization or data."""
import torch

def core(batch=2,particles=7,*,dtype=torch.float64,seed=618):
    g=torch.Generator().manual_seed(seed)
    h=torch.randn(batch,particles,128,generator=g,dtype=dtype)
    z=torch.randn(batch,128,generator=g,dtype=dtype)
    f=torch.randn(batch,particles,17,generator=g,dtype=dtype)
    f[...,[11,13]]=f[...,[11,13]].tanh()
    valid=torch.ones(batch,particles,dtype=torch.bool)
    if particles>2:valid[0,1::3]=False
    return h,z,f,valid

def learning_batch(events=20,particles=7):
    from .runtime import fixed_batch
    row=fixed_batch(events,particles);f=row[0]['pf_features'];labels=row[1]['_label_']
    f[:,:10]=torch.nn.functional.one_hot(labels,10).float()[:,:,None]*3
    return row
