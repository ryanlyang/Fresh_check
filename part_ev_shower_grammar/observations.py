"""Scoped dtype observations; no retained autograd tensors or mutable caches."""
from contextvars import ContextVar
from contextlib import contextmanager
PRECISION=ContextVar('shower_precision',default=None)
DIAGNOSTICS=ContextVar('shower_diagnostics',default=None)

def observe(name,*values):
    current=PRECISION.get()
    if current is not None:current.setdefault(name,set()).update(str(x.dtype) for x in values)

@contextmanager
def collect(enabled=False):
    row={};token=DIAGNOSTICS.set(row if enabled else None)
    try:yield row
    finally:DIAGNOSTICS.reset(token)

def record(key,value):
    current=DIAGNOSTICS.get()
    if current is not None:current[key]=value

def summaries(posterior,U,G,E,raw,mi_eta,mi_xi,delta,tree):
    if DIAGNOSTICS.get() is None:return
    import torch
    with torch.no_grad():
        def state(logp):
            p=logp.exp();entropy=-(p*logp).sum(1)
            return dict(rows=len(p),occupancy=p.mean(0).cpu().tolist() if len(p) else [],
                entropy=float(entropy.mean()) if len(p) else 0.,effective_states=float(entropy.exp().mean()) if len(p) else 0.,
                maximum=float(p.max()) if p.numel() else 0.,saturation_fraction=float((p>.99).float().mean()) if p.numel() else 0.)
        record('states',state(posterior.logq));record('modes',state(posterior.lognu))
        for name,indices in tree['diagnostic_groups'].items():record('states_'+name,state(posterior.logq[indices]))
        def magnitudes(x):
            return dict(rms=float(x.square().mean().sqrt()) if x.numel() else 0.,maximum=float(x.abs().max()) if x.numel() else 0.,
                saturation_fraction=float((x.abs()>3).float().mean()) if x.numel() else 0.)
        record('raw_potentials',{n:magnitudes(x.float()) for n,x in zip(('U','G','E'),raw)})
        record('bounded_potentials',{n:magnitudes(x) for n,x in zip(('U','G','E'),(U,G,E))})
        record('local_mi',dict(node=float(mi_eta.mean()) if mi_eta.numel() else 0.,edge=float(mi_xi.mean()) if mi_xi.numel() else 0.))
        record('correction_rms',float(delta.square().mean().sqrt()))
