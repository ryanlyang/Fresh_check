"""Pair/view angular contrasts: normalized shape PLUS opening-angle amplitude."""
import math
import torch
from .config import SCIENCE as C
from .geometry import distance,chart_distance,normalized,finite
from .observations import typed

PAIRS=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))


def bounded(x):
    v=torch.log1p(x)
    return v/(1+v)


def tile(x,g,axes,pairs,*,alternative=False):
    """No constituent-feature expansion across pairs/views/scales."""
    a=[p[0] for p in pairs];b=[p[1] for p in pairs]
    pt=g['pt'];valid=g['usable'];n=g['n'].clamp_min(1).double()
    ha=axes['support'][:,a];hb=axes['support'][:,b]
    live=axes['active'][:,a]&axes['active'][:,b]&(ha>0)&(hb>0)
    safe_total=torch.where(g['total_pt']>0,g['total_pt'],torch.ones_like(g['total_pt']))
    fa=ha/safe_total[:,None];fb=hb/safe_total[:,None]
    total=ha+hb;harmonic=2*ha*hb/torch.where(live,total,torch.ones_like(total))
    hs=torch.where(live,harmonic,torch.ones_like(harmonic))
    sigma=1/(1+(pt[:,None]/(C['softness']*hs[...,None])).square())
    sigma=torch.where(live[...,None]&valid[:,None],sigma,torch.zeros_like(sigma))
    u=torch.stack((sigma*g['z'][:,None],sigma/n[:,None,None]),2)
    mass=u.sum(-1);squared=u.square().sum(-1)
    eff=mass.square()/torch.where(squared>0,squared,torch.ones_like(squared))
    ma=axes['m'][:,:,a].transpose(1,2);mb=axes['m'][:,:,b].transpose(1,2)
    denom=(pt[:,None]*ma.square()).sum(-1)*(pt[:,None]*mb.square()).sum(-1)
    # An assignment column may underflow to zero at extreme separation. Its
    # overlap is undefined, not evidence for independent axes. Mask that pair.
    live=live&(denom>0)
    u=torch.where(live[:,:,None,None],u,torch.zeros_like(u))
    mass=torch.where(live[...,None],mass,torch.zeros_like(mass))
    eff=torch.where(live[...,None],eff,torch.zeros_like(eff))
    overlap=(pt[:,None]*ma*mb).sum(-1)/torch.where(live,denom,torch.ones_like(denom)).sqrt()
    if bool(((overlap< -1e-10)|(overlap>1+1e-10)).any()):raise FloatingPointError('Invalid axis overlap')
    overlap=overlap.clamp(0,1)
    dd=chart_distance(axes['y'][:,a],axes['phi'][:,a],axes['y'][:,b],axes['phi'][:,b])
    dab=distance(axes['y'][:,a],axes['phi'][:,a],axes['y'][:,b],axes['phi'][:,b])
    gate=fa/(fa+.02)*fb/(fb+.02)*dd/(dd+.05**2)*(1-overlap)*mass[...,1]/(mass[...,1]+.02)
    gate=torch.where(live&axes['supported'][:,None],gate,torch.zeros_like(gate))
    da=distance(axes['y'][:,a,None],axes['phi'][:,a,None],g['y'][:,None],g['phi'][:,None])
    db=distance(axes['y'][:,b,None],axes['phi'][:,b,None],g['y'][:,None],g['phi'][:,None])
    smoothing=x.new_tensor(C['smoothing']).double().square()/2
    aa=da[:,:,None,:]+smoothing[None,None,:,None]
    bb=db[:,:,None,:]+smoothing[None,None,:,None]
    log_i=torch.logaddexp(-aa.log(),-bb.log())
    if alternative:
        # Optional capacity-preserving additive J comparison; never a full job by default.
        log_a=torch.logaddexp(-(aa+smoothing[None,None,:,None]).log(),
                             -(bb+smoothing[None,None,:,None]).log())
        ratio=(log_a-log_i).exp()
    else:
        log_a=-aa.log()-bb.log()
        ratio=dab[...,None,None]/(aa+bb)
    with torch.profiler.record_function('radiation.kernels'):
        allowed=(u>0)[:,:,:,None,:]
        safe_u=torch.where(u>0,u,torch.ones_like(u))
        pi_a,la=normalized(safe_u.log()[:,:,:,None,:]+log_a[:,:,None],allowed)
        pi_i,li=normalized(safe_u.log()[:,:,:,None,:]+log_i[:,:,None],allowed)
        rr=ratio[:,:,None].expand_as(pi_a)
        relative=(pi_i*rr).sum(-1)
    with torch.profiler.record_function('radiation.statistics'):
        mu=torch.einsum('bpvsn,bnd->bpvsd',pi_i,x)
        contrast=torch.einsum('bpvsn,bnd->bpvsd',pi_a-pi_i,x)
        p0=u/torch.where(mass>0,mass,torch.ones_like(mass))[...,None]
        br=bounded(rr)
        bmean=(p0[:,:,:,None]*br).sum(-1);bsecond=(p0[:,:,:,None]*br.square()).sum(-1)
        lm=torch.logaddexp(la,li)-math.log(2)
        js=.5*(pi_a*(la-lm)+pi_i*(li-lm)).sum(-1)
        if bool(((js< -1e-12)|(js>math.log(2)+1e-12)).any()):raise FloatingPointError('Invalid Jensen-Shannon divergence')
        js=js.clamp(0,math.log(2))
        sa=pi_a.square().sum(-1);si=pi_i.square().sum(-1)
        na=1/torch.where(sa>0,sa,torch.ones_like(sa))/n[:,None,None,None]
        ni=1/torch.where(si>0,si,torch.ones_like(si))/n[:,None,None,None]
        for support in (na,ni):
            bad=live[:,:,None,None]&((support<1/n[:,None,None,None]-1e-10)|(support>1+1e-10))
            if bool(bad.any()):raise FloatingPointError('Invalid normalized effective support')
        scalars=torch.stack((bounded(relative),bmean,bsecond,js,na,ni),-1)
        blocks=torch.cat((mu,contrast,scalars),-1)
        blocks=torch.where(live[:,:,None,None,None],blocks,torch.zeros_like(blocks))
        ca=axes['c'][:,a];cb=axes['c'][:,b]
        nn=n[:,None];nea=axes['neff'][:,a];neb=axes['neff'][:,b]
        balance=4*fa*fb/torch.where(live,(fa+fb).square(),torch.ones_like(fa))
        physical=torch.stack((fa+fb,(fa-fb).square(),dd/(dd+.8**2),overlap,
            (nea+neb)/(2*nn),(nea-neb).square()/nn.square(),mass[...,0],mass[...,1],
            eff[...,0]/nn,eff[...,1]/nn,gate,balance),-1)
        features=torch.cat((ca+cb,(ca-cb).square(),blocks.flatten(2),physical),-1)
        features=torch.where(live[...,None],features,torch.zeros_like(features))
        finite(features,'pair features');finite(gate,'pair gate')
        if features.shape[-1]!=356:raise ValueError('Radiation pair feature order/count changed')
    typed('kernels',pi_a);typed('statistics',features)
    return features,gate,mass,dict(pi_a=pi_a,pi_i=pi_i,ratio=rr,relative=relative,js=js,blocks=blocks,base_weights=u)
