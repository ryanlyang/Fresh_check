"""Forward-scoped detached covariance diagnostics, never retained per-event graphs."""
from contextvars import ContextVar
from contextlib import contextmanager

OBSERVE=ContextVar('covariance_observe',default=None)
PRECISION=ContextVar('covariance_precision',default=None)
HEALTH=ContextVar('covariance_health',default=None)
COUNTERS=('events','low_support','singletons','zero_covariance','floor_dominated','active','offdiagonal',
          'diagonal_repairs','projection_saturated','score_saturated')
MAXIMA=('mass_error_max','skew_max','root_residual_max','coupled_residual_max','trace_max','neff_max',
        'alpha_max','offdiagonal_fraction_max','entropy_max','correction_max')
MINIMA=('trace_min','neff_min','alpha_min','entropy_min','floor_slack_min')
HEALTH_KEYS=set(COUNTERS+MAXIMA+MINIMA)

@contextmanager
def core_health():
    row={};token=HEALTH.set(row)
    try:yield row
    finally:HEALTH.reset(token)

def record_health(data,correction):
    row=HEALTH.get()
    if row is None:return
    import torch
    from .config import SCIENCE
    with torch.no_grad():
        m=data['moment'];c=m['covariance'];n=m['n'];tr=m['trace'];pi=m['pi']
        diagonal=c.diagonal(dim1=-2,dim2=-1)
        norm=c.square().sum((-1,-2))
        off=(norm-diagonal.square().sum(-1)).clamp_min(0)/norm.clamp_min(1e-300)
        entropy=-(pi*torch.where(pi>0,pi,torch.ones_like(pi)).log()).sum(-1)/torch.where(n>1,n.log(),torch.ones_like(n))
        counters=[n.new_tensor(len(n)),(n<=4).sum(),(n==1).sum(),(tr==0).sum(),
            (tr<=32*SCIENCE['absolute_floor']).sum(),(data['gate']>0).sum(),(off>1e-12).sum(),
            m['diagonal_repairs'].sum(),(m['x'].abs()>.99).sum(),(m['score'].abs()>1.99).sum()]
        maxima=[m['mass_error'].max(),m['skew'].max(),data['root_residual'].max(),data['coupled_residual'].max(),
            tr.max(),m['neff'].max(),data['alpha'].max(),off.max(),entropy.max(),correction.abs().max()]
        minima=[tr.min(),m['neff'].min(),data['alpha'].min(),entropy.min(),m['floor_slack'].min()]
        values=torch.stack([v.double() for v in counters+maxima+minima]).cpu().tolist()
    old=bool(row)
    for k,v in zip(COUNTERS,values[:len(COUNTERS)]):row[k]=row.get(k,0)+int(v)
    pos=len(COUNTERS)
    for k,v in zip(MAXIMA,values[pos:pos+len(MAXIMA)]):row[k]=max(row.get(k,0.),v)
    for k,v in zip(MINIMA,values[pos+len(MAXIMA):]):row[k]=min(row[k],v) if old else v

@contextmanager
def collect(enabled=True):
    result={};token=OBSERVE.set(result if enabled else None)
    try:yield result
    finally:OBSERVE.reset(token)

def typed(name,tensor):
    row=PRECISION.get()
    if row is not None:row.setdefault(name,set()).add(str(tensor.dtype))
    return tensor

def record(values):
    row=OBSERVE.get()
    if row is None:return
    for name,value in values.items():
        a=value.detach().float()
        row[name]=dict(min=float(a.min()),max=float(a.max()),mean=float(a.mean()))
