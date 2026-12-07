"""Independent tiny-loop Lorentz-matrix and scalar feature references."""
import math
import torch
from torch.nn import functional as F
from .config import PHYS as P

def minkowski(a,b):return a[...,0]*b[...,0]-(a[...,1:]*b[...,1:]).sum(-1)

def boost_matrix(beta):
    if beta.shape!=(3,) or beta.dtype!=torch.float64:raise ValueError('One double velocity required')
    square=(beta*beta).sum();gamma=(1-square).rsqrt()
    coefficient=(gamma-1)/square if float(square.detach())>1e-20 else beta.new_tensor(.5)
    top=torch.cat((gamma[None],-gamma*beta))
    bottom=torch.cat((-gamma*beta[:,None],torch.eye(3,dtype=beta.dtype,device=beta.device)+coefficient*beta[:,None]*beta[None,:]),1)
    return torch.cat((top[None],bottom),0)

def matrix_boost(q,beta):
    rows=[]
    for j in range(len(q)):
        rows.append(torch.stack([torch.stack([boost_matrix(beta[j,r])@particle for particle in q[j]]) for r in range(beta.shape[1])]))
    return torch.stack(rows)

def scalar_pair_features(core,prepared,frame,*,start=0,stop=None):
    """Independent scalar/Minkowski pair formula; only tiny oracle fixtures."""
    stop=prepared.q.shape[1] if stop is None else stop;B,N=prepared.q.shape[:2]
    if N>8:raise ValueError('No quadratic FP64 production path in the oracle')
    output=[]
    for b in range(B):
        query=[]
        for i in range(start,stop):
            sender=[]
            for j in range(N):
                e_i,e_j=core.e[b,frame,i],core.e[b,frame,j]
                norm_i=core.k[b,frame,i].square().sum();norm_j=core.k[b,frame,j].square().sum();S=core.S[b,frame]
                den_i=norm_i+(P['eps_direction']*S).square();den_j=norm_j+(P['eps_direction']*S).square()
                cosine=(e_i*e_j-minkowski(prepared.q[b,i],prepared.q[b,j]))/(den_i*den_j).sqrt()
                distance=.5*(1-cosine.clamp(-1,1))*norm_i/den_i*norm_j/den_j if i!=j else S.new_zeros(())
                z_i,z_j=e_i/S,e_j/S;ell=lambda z:torch.log((z+P['eps_z'])/(1+P['eps_z']))/math.log((1+P['eps_z'])/P['eps_z'])
                fields=[ell(z_i),ell(z_j),(z_i-z_j)/(z_i+z_j+P['eps_z']),z_i+z_j,distance,
                    torch.log1p(64*distance)/math.log(65),core.h[b,frame,i],core.h[b,frame,j],norm_i/den_i,norm_j/den_j,
                    core.c[b,frame,i],core.c[b,frame,j],*core.globals[b,frame]]
                sender.append(torch.stack(fields))
            query.append(torch.stack(sender))
        output.append(torch.stack(query))
    return torch.stack(output)

def dense_encode(stage,bundle):
    """Direct tiny loop over jets/frames/pairs, no production chunk/checkpoint."""
    from .features import pair_features
    B,_,N=bundle.z.shape;results=[]
    for b in range(B):
        frames=[]
        for f in (0,1):
            args=tuple(v[b:b+1] for v in bundle.arguments(f))
            phi,pair,_=pair_features(*args,start=0,stop=N)
            rows=[]
            for i in range(N):
                cells=[]
                for j in range(N):
                    dtype=stage.encoder1.weight.dtype
                    x=F.gelu(stage.encoder1(phi[0,i,j]).to(dtype));x=stage.encoder2(x)
                    x=F.gelu(F.layer_norm(x.to(dtype),(32,),eps=1e-5))
                    cells.append(x*pair[0,i,j])
                rows.append(torch.stack(cells))
            frames.append(torch.stack(rows))
        results.append((frames[0]+frames[1])/2)
    return torch.stack(results)

def observers(q,c):
    """Independent scalar Minkowski-norm fallback and observer construction."""
    output=[]
    for j in range(len(q)):
        jet=sum((particle for particle in q[j]),torch.zeros_like(q[j,0]))
        def weight(A):
            rho=minkowski(A,A)/A[0].square()
            x=((rho-P['rho_lo'])/(P['rho_hi']-P['rho_lo'])).clamp(0,1)
            return x.square()*(3-2*x)
        base=weight(jet)*jet[1:]/jet[0];frames=[]
        for r in range(2):
            composite=sum((coefficient*particle for coefficient,particle in zip(c[j,r],q[j])),torch.zeros_like(jet))
            w=weight(composite);frames.append(w*composite[1:]/composite[0]+(1-w)*base)
        output.append(torch.stack(frames))
    return torch.stack(output)


def physical_views(q,c,valid):
    """Independent small active-jet reference, including all derived features.

    Uses explicit weighted vector sums, Minkowski masses, Lorentz matrices and
    scalar frame loops, rather than production geometry/normalization helpers.
    """
    if q.shape[1]>8 or not bool((q[:,:,0].sum(1)>0).all()):
        raise ValueError('Small active physical oracle only')
    beta=observers(q,c);boosted=matrix_boost(q,beta);rows=[]
    for b in range(len(q)):
        jet=sum((p for p in q[b]),torch.zeros_like(q[b,0]))
        def weight(vector):
            rho=minkowski(vector,vector)/vector[0].square()
            t=((rho-P['rho_lo'])/(P['rho_hi']-P['rho_lo'])).clamp(0,1)
            return t*t*(3-2*t)
        jet_weight=weight(jet);frames=[]
        for r in range(2):
            composite=sum((a*p for a,p in zip(c[b,r],q[b])),torch.zeros_like(jet))
            energy=boosted[b,r,:,0].clamp_min(0).masked_fill(~valid[b],0)
            momentum=boosted[b,r,:,1:].masked_fill(~valid[b,:,None],0)
            total=sum((e for e in energy),energy.new_zeros(()))
            fraction=energy/total
            ell=torch.log((fraction+P['eps_z'])/(1+P['eps_z']))/math.log((1+P['eps_z'])/P['eps_z'])
            norms=torch.stack([m.dot(m) for m in momentum]);den=norms+(P['eps_direction']*total).square()
            direction=momentum/den.sqrt()[:,None];availability=norms/den
            masses=torch.stack([minkowski(p,p) for p in q[b]]).clamp_min(0)
            h=masses/(energy.square()+(P['eps_z']*total).square())
            gamma=(1-beta[b,r].dot(beta[b,r])).rsqrt()
            support=c[b,r].sum().square()/(valid[b].sum()*c[b,r].square().sum())
            globals=torch.stack((composite[0],support,weight(composite),jet_weight,
                gamma.log()/math.log(P['gamma_scale']),total.log()/math.log(P['energy_scale'])))
            frames.append(dict(e=energy,k=momentum,S=total,z=fraction,ell=ell,direction=direction,
                availability=availability,h=h.clamp(0,1),globals=globals))
        rows.append({name:torch.stack([f[name] for f in frames]) for name in frames[0]})
    return {name:torch.stack([row[name] for row in rows]) for name in rows[0]}
