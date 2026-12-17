"""Fixed public synthetic inputs; never production data or extra training exposure."""
import math
import torch

def batch(events=2,particles=7,*,seed=2409,counts=None):
    g=torch.Generator().manual_seed(seed)
    eps=torch.randn(events,particles,4,generator=g,dtype=torch.float64)
    y=torch.arange(events)%10
    counts=torch.as_tensor(counts if counts is not None else [particles,max(1,particles-1)]*(events//2)+[particles]*(events%2))
    points=torch.empty(events,2,particles,dtype=torch.float64)
    features=torch.empty(events,17,particles,dtype=torch.float64)
    vectors=torch.empty(events,4,particles,dtype=torch.float64)
    mask=torch.arange(particles)[None,None,:]<counts[:,None,None]
    for b in range(events):
        n=int(counts[b]);j=torch.arange(n);u=(j.double()+1)/(n+1);yy=int(y[b])
        pt=20+2*yy+u+.01*eps[b,:n,0]
        eta=.15*torch.sin(math.pi*u+yy/10)+.001*eps[b,:n,1]
        phi=.15*torch.cos(2*math.pi*u-yy/10)+.001*eps[b,:n,2]
        px=pt*phi.cos();py=pt*phi.sin();pz=pt*eta.sinh();energy=(pt.square()+pz.square()+1).sqrt()
        jetpt=torch.hypot(px.sum(),py.sum())
        f=features[b,:,:n]
        f[:5]=torch.stack((.7*(pt.log()-1.7),.7*(energy.log()-2),.7*((pt/jetpt).log()+4.7),.7*((energy/energy.sum()).log()+4.7),4*(torch.hypot(eta,phi)-.2))).clamp(-5,5)
        kind=(yy+j)%5
        f[5]=torch.where((kind==1)|(kind==2),0.,(-1.)**(yy+j))
        f[6:11]=torch.nn.functional.one_hot(kind,5).T
        f[11]=torch.tanh(.3*(yy-4.5)+.02*torch.sin(j.double()+1)+.005*eps[b,:n,3])
        f[12]=.1+.01*(j%3);f[13]=torch.tanh(.15*(yy-4.5)+.03*torch.cos(j.double()+1));f[14]=.2+.02*(j%2)
        f[15]=eta;f[16]=phi;points[b,:,:n]=torch.stack((eta,phi));vectors[b,:,:n]=torch.stack((px,py,pz,energy))
        wrap=torch.arange(particles)%n
        features[b]=features[b,:,:n][:,wrap];points[b]=points[b,:,:n][:,wrap];vectors[b]=vectors[b,:,:n][:,wrap]
    return (dict(pf_points=points.float(),pf_features=features.float(),pf_vectors=vectors.float(),pf_mask=mask),{'_label_':y},{})

def learning_batch():return batch(20,9,seed=719101,counts=[7+b%3 for b in range(20)])

def structural_cases():
    """Fixed domain/invariance witnesses, separate from optimization fixtures."""
    def inputs(n):
        raw=batch(2,n)[0]
        return [raw[k] for k in ('pf_points','pf_features','pf_vectors','pf_mask')]
    base=inputs(65);order=torch.randperm(65,generator=torch.Generator().manual_seed(765))
    poison=[t.clone() for t in base]
    for t in poison[:3]:t.masked_fill_(~poison[3],float('nan'))
    duplicates=[t[:,:,:1].expand(-1,-1,2).clone() for t in base];duplicates[3].fill_(True)
    extreme=inputs(3);extreme[1][:,:5]*=1e6
    collinear=inputs(3);collinear[2][:,0]=1e-6;collinear[2][:,1]=torch.tensor([1e-10,-1e-10,0.]);collinear[2][:,2]=1e-6;collinear[2][:,3]=1
    return dict(wrapped=base,permuted=[t[:,:,order] for t in base],poisoned=poison,
                duplicates=duplicates,singleton=inputs(1),extreme=extreme,near_collinear=collinear)

def dropout_masks(b,n,*,seed=817,dtype=torch.float64):
    g=torch.Generator().manual_seed(seed)
    draw=lambda shape:(torch.rand(shape,generator=g)>=.1).to(dtype)
    return [dict(family=draw((b,n,4,4,4)),family_diagonal=draw((b,n,4,4)),
      family_output=draw((b,n,4,64)),particle=draw((b,8,n,n)),particle_output=draw((b,n,4,64)),
      ffn_activation=draw((b,n,4,256)),ffn_output=draw((b,n,4,64))) for _ in range(8)]
