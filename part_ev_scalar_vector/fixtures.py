"""Deterministic diagnostic inputs and explicit component-shared masks."""
import math
import torch

def core(batch=2,particles=7,*,dtype=torch.float64,seed=618):
    g=torch.Generator().manual_seed(seed)
    x=.3*torch.randn(batch,particles,19,generator=g,dtype=dtype)
    p=3*torch.randn(batch,particles,4,generator=g,dtype=dtype)
    mask=torch.ones(batch,particles,dtype=torch.bool)
    if particles>2:mask[0,1]=False
    return x,p,mask

def masks(batch,length,width,vector_width,heads,depth,*,seed=817,p=.1,dtype=torch.float64):
    g=torch.Generator().manual_seed(seed)
    def draw(shape):return (torch.rand(shape,generator=g)>=p).to(dtype)/(1-p)
    return [dict(attention=draw((batch,heads,length,length)),attn_scalar=draw((batch,length,width)),
        attn_vector=draw((batch,length,vector_width,1)),ffn_scalar=draw((batch,length,width)),
        ffn_vector=draw((batch,length,vector_width,1))) for _ in range(depth)]

def lorentz(rapidity=1.1,angle=.37,*,dtype=torch.float64):
    boost=torch.eye(4,dtype=dtype);c=math.cosh(rapidity);s=math.sinh(rapidity)
    boost[0,0]=boost[1,1]=c;boost[0,1]=boost[1,0]=s
    rotation=torch.eye(4,dtype=dtype);rotation[1,1]=rotation[2,2]=math.cos(angle)
    rotation[1,2]=-math.sin(angle);rotation[2,1]=math.sin(angle)
    return rotation@boost

def learning_batch(events=20,particles=7):
    """Every class has a repeated distinctive ordinary feature; no extra objective."""
    g=torch.Generator().manual_seed(2091);labels=torch.arange(events)%10
    features=.03*torch.randn(events,17,particles,generator=g)
    for i in range(events):features[i,labels[i],:]+=2
    spatial=torch.randn(events,3,particles,generator=g)
    energy=spatial.square().sum(1,keepdim=True).sqrt()+1
    return (dict(pf_points=torch.randn(events,2,particles,generator=g)*.2,pf_features=features,
        pf_vectors=torch.cat((spatial,energy),1),pf_mask=torch.ones(events,1,particles,dtype=torch.bool)),
        {'_label_':labels},{})
