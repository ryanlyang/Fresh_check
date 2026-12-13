"""Frozen diagnostic populations; no JetClass/test payload is used here."""
import torch

def core(batch=2,particles=7,*,dtype=torch.float64,seed=618):
    g=torch.Generator().manual_seed(seed)
    x=.3*torch.randn(batch,particles,19,generator=g,dtype=dtype)
    # Ensure close neighbors, nonzero signed phases, displaced/PID contrasts.
    x[...,17]=torch.linspace(-.08,.09,particles,dtype=dtype)
    x[...,18]=torch.linspace(-.07,.12,particles,dtype=dtype)
    p=3*torch.randn(batch,particles,4,generator=g,dtype=dtype);p[...,3]=torch.arange(1,particles+1,dtype=dtype)
    mask=torch.ones(batch,particles,dtype=torch.bool)
    if particles>2:mask[0,1]=False
    return x,p,mask

def masks(batch,length,width,depth,*,seed=817,dtype=torch.float64):
    g=torch.Generator().manual_seed(seed)
    return [tuple((torch.rand(batch,length,width,generator=g)>=.1).to(dtype)/.9 for _ in range(2)) for _ in range(depth)]

def learning_batch(events=20,particles=7):
    g=torch.Generator().manual_seed(2091);labels=torch.arange(events)%10
    f=.03*torch.randn(events,17,particles,generator=g)
    for i in range(events):f[i,labels[i],:]+=2
    p=torch.randn(events,3,particles,generator=g);e=p.square().sum(1,keepdim=True).sqrt()+1
    coordinates=torch.stack((torch.linspace(-.08,.09,particles),torch.linspace(-.07,.12,particles)))[None].expand(events,-1,-1).clone()
    return dict(pf_points=coordinates,pf_features=f,pf_vectors=torch.cat((p,e),1),
        pf_mask=torch.ones(events,1,particles,dtype=torch.bool)),{'_label_':labels},{}
