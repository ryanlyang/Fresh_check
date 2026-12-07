"""Differentiable O(B*F*N) FP64 physics; no constituent-pair FP64 bank."""
from dataclasses import dataclass
import math
import torch
from .config import PHYS as P
from .observations import observe,COUNTERS,DIAGNOSTICS,record

@dataclass(frozen=True)
class Prepared:
    q:torch.Tensor
    proxy:torch.Tensor
    valid:torch.Tensor
    active:torch.Tensor
    unsupported:torch.Tensor
    healthy:torch.Tensor
    count:torch.Tensor
    energy:torch.Tensor
    lifted:torch.Tensor
    deficit:torch.Tensor
    wJ:torch.Tensor
    beta_base:torch.Tensor
    rhoJ:torch.Tensor

@dataclass(frozen=True)
class PhysicalFrames:
    c:torch.Tensor
    C:torch.Tensor
    beta:torch.Tensor
    gamma:torch.Tensor
    u:torch.Tensor
    rho:torch.Tensor
    rhoC:torch.Tensor
    w:torch.Tensor
    e:torch.Tensor
    k:torch.Tensor
    S:torch.Tensor
    z:torch.Tensor
    ell:torch.Tensor
    direction:torch.Tensor
    availability:torch.Tensor
    h:torch.Tensor
    globals:torch.Tensor
    active:torch.Tensor
    healthy:torch.Tensor
    negative_roundings:torch.Tensor

def smooth_weight(rho):
    x=((rho-P['rho_lo'])/(P['rho_hi']-P['rho_lo'])).clamp(0,1)
    return x*x*(3-2*x)

def velocity_rho(A,active):
    """Time-normalized future vector, safe inactive dummy before division."""
    finite=torch.isfinite(A).all(-1);good=finite&(A[...,0]>0)
    enabled=active&good
    e=torch.where(enabled,A[...,0],torch.ones_like(A[...,0]))
    p=torch.where(enabled[...,None],A[...,1:],torch.zeros_like(A[...,1:]))
    norm=torch.linalg.vector_norm(p,dim=-1);raw=(e-norm)*(e+norm)/e.square()
    healthy=(~active)|((good)&torch.isfinite(raw)&(raw>=-P['rho_roundoff'])&(raw<=1+P['rho_roundoff']))
    return p/e[...,None],raw.clamp(0,1),healthy

def prepare(vectors,valid):
    if vectors.ndim!=3 or vectors.shape[1]!=4 or valid.shape!=(vectors.shape[0],vectors.shape[2]):raise ValueError('Expected native B,4,N and B,N')
    if not 1<=vectors.shape[2]<=128:raise ValueError('Particle limit is 128')
    with torch.autocast(vectors.device.type,enabled=False):
        raw=vectors.transpose(1,2).double().masked_fill(~valid[:,:,None],0)
        finite=torch.isfinite(raw).all(-1);nonnegative=raw[:,:,3]>=0
        raw_health=((finite&nonnegative)|~valid).all(1)&valid.any(1)
        safe=torch.where((finite&nonnegative)[:,:,None],raw,torch.zeros_like(raw))
        spatial=safe[:,:,:3];energy=safe[:,:,3];momentum=torch.linalg.vector_norm(spatial,dim=2)
        derived_finite=torch.isfinite(momentum);raw_health=raw_health&derived_finite.all(1)
        momentum=torch.where(derived_finite,momentum,torch.zeros_like(momentum))
        deficit=(momentum-energy).clamp_min(0);scale=torch.maximum(torch.maximum(energy,momentum),energy.new_tensor(P['energy_epsilon']))
        roundoff_ok=deficit<=P['causal_relative']*scale
        unsupported=((~roundoff_ok)&valid).any(1)
        # A grossly noncausal input is not repaired. Its whole new branch is
        # disabled below; only accepted roundoff lifts define a causal proxy.
        proxy_energy=torch.where(roundoff_ok,torch.maximum(energy,momentum),energy)
        proxy=torch.cat((proxy_energy[:,:,None],spatial),2).masked_fill(~valid[:,:,None],0)
        total=proxy.sum(1);count=valid.sum(1);EJ=total[:,0]
        active=(count>=2)&(EJ>P['energy_epsilon'])&~unsupported&raw_health&torch.isfinite(total).all(1)
        den=torch.where(active,EJ,torch.ones_like(EJ))
        numerator=torch.where(active[:,None,None],proxy,torch.zeros_like(proxy))
        q=numerator/den[:,None,None]
        betaJ,rhoJ,rho_health=velocity_rho(q.sum(1),active);wJ=smooth_weight(rhoJ)
        beta_base=wJ[:,None]*betaJ
        health=raw_health&torch.isfinite(total).all(1)&rho_health&torch.isfinite(q).all((1,2))
        lifted=(deficit>0)&roundoff_ok&valid&~unsupported[:,None]
        counter=COUNTERS.get()
        if counter is not None:
            if counter:raise ValueError('Physical inputs prepared more than once in a forward')
            counter.update(jets=count.new_tensor(len(valid)),unsupported=unsupported.sum(),inactive=(~active).sum(),
                singleton=(count==1).sum(),zero_energy=(EJ<=P['energy_epsilon']).sum(),proxy_lifted_particles=lifted.sum(),
                negative_energy_roundings=count.new_zeros(()))
        if DIAGNOSTICS.get() is not None:
            record('proxy',dict(unsupported=int(unsupported.sum()),lifted_particles=int(lifted.sum()),
                maximum_relative_deficit=float((deficit/scale).max()),inactive=int((~active).sum()),jets=len(valid)))
        return Prepared(q,proxy,valid,active,unsupported,health,count,EJ,lifted,deficit,wJ,beta_base,rhoJ)

def boost(q,beta,gamma):
    dot=torch.einsum('bfc,bnc->bfn',beta,q[:,:,1:])
    e=gamma[:,:,None]*(q[:,None,:,0]-dot)
    coefficient=gamma.square()/(gamma+1)
    k=q[:,None,:,1:]+(coefficient[:,:,None]*dot-gamma[:,:,None]*q[:,None,:,0])[:,:,:,None]*beta[:,:,None,:]
    return e,k

def construct(prepared,c,stage='fixture'):
    p=prepared;device=c.device
    if c.shape!=(len(p.valid),2,p.valid.shape[1]) or c.dtype!=torch.float64:raise ValueError('Two FP64 coefficient views required')
    with torch.autocast(device.type,enabled=False):
        valid=p.valid;finite=torch.isfinite(c).all((1,2));complement=(c.sum(1)-valid.to(c.dtype)).abs().amax(1)<=1e-12
        positive=((c>0)|~valid[:,None,:]).all((1,2))
        c_safe=torch.where(torch.isfinite(c),c,torch.zeros_like(c)).masked_fill(~valid[:,None,:],0)
        active=p.active&finite&complement&positive
        with torch.profiler.record_function('frames.composites'):
            C=torch.einsum('bfn,bnc->bfc',c_safe,p.q);observe(stage+'.composites',c_safe,C)
        with torch.profiler.record_function('frames.observer'):
            betaC,rhoC,hc=velocity_rho(C,active[:,None].expand(-1,2));w=smooth_weight(rhoC)
            beta=w[:,:,None]*betaC+(1-w[:,:,None])*p.beta_base[:,None,:]
            beta=torch.where(active[:,None,None],beta,torch.zeros_like(beta))
            rho=1-beta.square().sum(2)
            bounds=torch.isfinite(rho)&(rho>=P['rho_lo']-P['rho_roundoff'])&(rho<=1+P['rho_roundoff'])
            ok=(~active[:,None])|bounds
            rho_safe=torch.where(active[:,None]&bounds,rho,torch.ones_like(rho))
            gamma=rho_safe.rsqrt();beta=torch.where(ok[:,:,None],beta,torch.zeros_like(beta))
            u=torch.cat((gamma[:,:,None],gamma[:,:,None]*beta),2)
            observe(stage+'.observer',beta,rho,gamma,u,w)
        with torch.profiler.record_function('frames.boost'):
            e_raw,k=boost(p.q,beta,gamma)
            energy_ok=torch.isfinite(e_raw).all((1,2))&(e_raw>=-P['negative_energy_roundoff']).all((1,2))
            rounded=((e_raw<0)&valid[:,None,:]).sum()
            e=e_raw.clamp_min(0).masked_fill(~valid[:,None,:],0);k=k.masked_fill(~valid[:,None,:,None],0)
            observe(stage+'.boost',e,k)
        with torch.profiler.record_function('frames.derived'):
            S_raw=e.sum(2);sum_ok=(torch.isfinite(S_raw)&(S_raw>0))|~active[:,None]
            S=torch.where(active[:,None]&sum_ok,S_raw,torch.ones_like(S_raw))
            z=e/S[:,:,None]
            ell=torch.log((z+P['eps_z'])/(1+P['eps_z']))/math.log((1+P['eps_z'])/P['eps_z'])
            k2=k.square().sum(3);den=k2+(P['eps_direction']*S[:,:,None]).square()
            direction=k/den.sqrt()[:,:,:,None];availability=k2/den
            mass2=(p.q[:,:,0].square()-p.q[:,:,1:].square().sum(2)).clamp_min(0)
            h_raw=mass2[:,None,:]/(e.square()+(P['eps_z']*S[:,:,None]).square())
            h_ok=torch.isfinite(h_raw).all((1,2))&((h_raw>=-P['h_roundoff'])&(h_raw<=1+P['h_roundoff'])).all((1,2))
            h=h_raw.clamp(0,1)
            support=c_safe.sum(2).square()/(p.count.clamp_min(1)[:,None]*c_safe.square().sum(2).clamp_min(1e-300))
            globals=torch.stack((C[:,:,0],support,w,p.wJ[:,None].expand(-1,2),gamma.log()/math.log(P['gamma_scale']),
                S.log()/math.log(P['energy_scale'])),2)
            normalized=((z.sum(2)-1).abs()<=P['z_sum_atol'])|~active[:,None]
            health=p.healthy&finite&complement&positive&hc.all(1)&ok.all(1)&energy_ok&sum_ok.all(1)&h_ok&normalized.all(1)
            health=health&torch.stack([torch.isfinite(x).flatten(1).all(1) for x in (ell,direction,availability,globals)]).all(0)
            observe(stage+'.derived',z,ell,direction,availability,h,globals)
            counter=COUNTERS.get()
            if counter is not None:counter['negative_energy_roundings']=counter['negative_energy_roundings']+rounded
            if DIAGNOSTICS.get() is not None:
                with torch.no_grad():
                    separation=(u[:,0,0]*u[:,1,0]-(u[:,0,1:]*u[:,1,1:]).sum(1)-1)
                    record(stage,dict(gamma_max=float(gamma.max()),rho_min=float(rho.min()),
                        fallback_fraction=float((w<1).double().mean()),transition_fraction=float(((w>0)&(w<1)).double().mean()),
                        whole_jet_fallback_fraction=float((p.wJ<1).double().mean()),coefficient_min=float(c_safe[valid[:,None,:].expand_as(c_safe)].min()),
                        coefficient_max=float(c_safe.max()),support_mean=float(support.mean()),energy_fraction_mean=float(C[:,:,0].mean()),
                        assignment_difference=float((c_safe[:,0]-c_safe[:,1]).abs().mean()),observer_separation_mean=float(separation.mean()),
                        observer_separation_min=float(separation.min()),h_min=float(h_raw.min()),h_max=float(h_raw.max()),
                        z_sum_max_error=float((z.sum(2)[active]-1).abs().max()) if bool(active.any()) else 0.,
                        negative_energy_roundings=int(rounded),healthy=bool(health.all())))
                    # Detached observations only: no diversity/entropy penalty,
                    # partition target or physics-dependent accuracy stopping.
                    entropy=-(c_safe.clamp_min(1e-300)*c_safe.clamp_min(1e-300).log()).sum((1,2))/p.count.clamp_min(1)/math.log(2)
                    energy_weights=c_safe*p.q[:,None,:,0]
                    energy_support=energy_weights.sum(2).square()/(p.count.clamp_min(1)[:,None]*energy_weights.square().sum(2).clamp_min(1e-300))
                    measures=dict(coefficient_entropy=entropy,energy_support=energy_support.mean(1),
                        energy_fraction=C[:,:,0].mean(1),observer_separation=separation,
                        assignment_difference=(c_safe[:,0]-c_safe[:,1]).abs().sum(1)/p.count.clamp_min(1))
                    strata={}
                    bins={'multiplicity_2_16':(p.count>=2)&(p.count<=16),
                        'multiplicity_17_64':(p.count>=17)&(p.count<=64),'multiplicity_65_128':p.count>=65,
                        'jet_rho_below_lo':p.rhoJ<P['rho_lo'],'jet_rho_transition':(p.rhoJ>=P['rho_lo'])&(p.rhoJ<P['rho_hi']),
                        'jet_rho_above_hi':p.rhoJ>=P['rho_hi'],
                        'energy_below_1':p.energy<1,'energy_1_1000':(p.energy>=1)&(p.energy<1000),'energy_above_1000':p.energy>=1000}
                    for name,selection in bins.items():
                        selected=selection&active;number=int(selected.sum())
                        strata[name]=dict(active_jets=number,**{k:float(v[selected].mean()) if number else None for k,v in measures.items()})
                    record(stage+'.collapse',dict(sample_jets=len(valid),active_jets=int(active.sum()),
                        strata=strata,feature_ranges={name:[float(value.min()),float(value.max())] for name,value in
                            [('z',z),('ell',ell),('availability',availability),('h',h),('globals',globals)]},
                        note='Detached sampled diagnostics; strata use prepared input energy units and proxy whole-jet rho. Not admission efficacy thresholds.'))
        return PhysicalFrames(c_safe,C,beta,gamma,u,rho,rhoC,w,e,k,S,z,ell,direction,availability,h,globals,active,health,rounded)
