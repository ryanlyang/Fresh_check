"""Permutation-invariant hard cells and three attached contextual refinements."""
import math
import torch
from torch.utils.checkpoint import checkpoint
from .config import SCIENCE as C
from .geometry import coordinates,chart_distance,wrapped,normalized,finite
from .observations import typed


def seeds(g):
    p=g['p'];valid=g['usable'];pt=g['pt'];jet=g['jet']
    # Only discrete comparisons detach. Anchor means retain duplicate gradients.
    theta=jet['phi'];co=theta.cos()[:,None];si=theta.sin()[:,None]
    keys=[g['y']-jet['y'][:,None],wrapped(g['phi']-theta[:,None]),pt,g['mass2'],
          p[...,0]*co+p[...,1]*si,-p[...,0]*si+p[...,1]*co,p[...,2],p[...,3]]
    keys=[v.detach() for v in keys];nearest=torch.full_like(pt,torch.inf)
    anchors=[];members=[];active=[];ties=[];margins=[]
    for k in range(4):
        safe_nearest=torch.where(torch.isfinite(nearest),nearest,torch.zeros_like(nearest))
        score=pt if k==0 else pt*safe_nearest/(safe_nearest+C['seed_separation']**2)
        allowed=valid if k==0 else valid&(nearest>0)
        score=torch.where(allowed,score,torch.zeros_like(score)).detach()
        top=score.max(-1,keepdim=True).values;live=top[:,0]>0
        tied=allowed&(score==top)&live[:,None];ties.append(tied.sum(-1))
        lower=score.topk(min(2,score.shape[-1]),dim=-1).values[:,-1] if score.shape[-1]>1 else torch.zeros_like(top[:,0])
        margins.append(torch.where(live,top[:,0]-lower,torch.zeros_like(lower)))
        for key in keys:
            minimum=torch.where(tied,key,torch.full_like(key,torch.inf)).min(-1,keepdim=True).values
            tied=tied&(key==minimum)
        tau=tied.to(p.dtype)/tied.sum(-1,keepdim=True).clamp_min(1)
        anchor=torch.einsum('bn,bnd->bd',tau,p)
        a=coordinates(anchor,live,composite=True)
        dd=chart_distance(g['y'],g['phi'],a['y'][:,None],a['phi'][:,None])
        nearest=torch.where(live[:,None],torch.minimum(nearest,dd),nearest)
        anchors.append(anchor);members.append(tau);active.append(live)
    return (torch.stack(anchors,1),torch.stack(members,-1),torch.stack(active,1),
            torch.stack(ties,1),torch.stack(margins,1))


def assignment(g,axis,context,x,active):
    a=coordinates(axis,active,composite=True)
    d=chart_distance(g['y'][...,None],g['phi'][...,None],a['y'][:,None],a['phi'][:,None])
    score=-d/(2*C['axis_sigma']**2)
    if context is not None:score=score+2*torch.tanh(torch.einsum('bnd,bad->bna',x,context)/math.sqrt(32))
    allowed=g['usable'][...,None]&active[:,None]
    return normalized(score,allowed)[0],a


def mean(m,hard,pt,x):
    w=m*(hard*pt)[...,None];den=w.sum(1)
    return torch.einsum('bna,bnd->bad',w,x)/torch.where(den>0,den,torch.ones_like(den))[...,None]


def refine(x,g,*,checkpointed=True,seed_data=None):
    x=x.double();seed,tau,active,ties,margins=seeds(g) if seed_data is None else seed_data
    h=g['z']/(g['z']+C['hardness']);p=g['p']*g['usable'][...,None]
    m,a=assignment(g,seed,None,x,active);c=mean(m,h,g['pt'],x)
    bad=active&~a['usable'];lifts=a['lifted'].sum(-1)
    def one(axis,context,xx,ss,pp,hh,yy,phi,pt,usable,aa):
        with torch.profiler.record_function('radiation.refinement'):
            gg=dict(y=yy,phi=phi,usable=usable)
            mm,_=assignment(gg,axis,context,xx,aa)
            result=C['anchor']*ss+(1-C['anchor'])*torch.einsum('bna,bnd->bad',mm*hh[...,None],pp)
            cc=mean(mm,hh,pt,xx);ag=coordinates(result,aa,composite=True)
            finite(cc,'axis contextual mean')
            return result,cc,mm,aa&~ag['usable'],ag['lifted'].sum(-1)
    axis=seed
    for _ in range(3):
        args=(axis,c,x,seed,p,h,g['y'],g['phi'],g['pt'],g['usable'],active)
        if checkpointed and torch.is_grad_enabled():
            axis,c,m,failed,lift=checkpoint(one,*args,use_reentrant=False,preserve_rng_state=True)
        else:axis,c,m,failed,lift=one(*args)
        bad=bad|failed;lifts=lifts+lift
    ag=coordinates(axis,active,composite=True)
    xi=C['anchor']*tau+(1-C['anchor'])*m*h[...,None]
    support=(xi*g['pt'][...,None]).sum(1)
    denominator=(xi*g['pt'][...,None]).square().sum(1)
    neff=support.square()/torch.where(denominator>0,denominator,torch.ones_like(denominator))
    typed('axes',axis);typed('assignments',m)
    return dict(p=axis,c=c,m=m,tau=tau,xi=xi,active=active,y=ag['y'],phi=ag['phi'],
        support=support,neff=neff,supported=g['supported']&~bad.any(-1)&(active.sum(-1)>=2),
        direction_failures=bad.any(-1),lifts=lifts,ties=ties,margins=margins)
