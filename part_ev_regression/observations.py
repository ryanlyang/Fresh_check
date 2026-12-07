"""Scoped, detached observations; never a persistent activation cache."""
from contextlib import contextmanager
from contextvars import ContextVar

OBSERVE = ContextVar('regression_observe',default=None)
PRECISION = ContextVar('regression_precision',default=None)

@contextmanager
def collect(enabled=True):
    result={}; token=OBSERVE.set(result if enabled else None)
    try: yield result
    finally: OBSERVE.reset(token)

def typed(name,tensor):
    row=PRECISION.get()
    if row is not None: row.setdefault(name,set()).add(str(tensor.dtype))
    return tensor

def record(name,flags,statistics):
    row=OBSERVE.get()
    if row is not None:
        from .regression import HEALTH_NAMES,STAT_NAMES
        import torch
        values=statistics.detach().float().cpu();health=flags.detach().cpu()
        # Never emit per-particle or per-jet arrays. Log size is independent of B/N.
        quantiles=torch.quantile(values,torch.tensor([.05,.5,.95]),dim=0)
        row[name]=dict(healthy=bool(health.all()),jets=len(values),
            failed_health={n:int((~health[:,i]).sum()) for i,n in enumerate(HEALTH_NAMES)},
            statistics={n:dict(min=float(values[:,i].min()),max=float(values[:,i].max()),
                mean=float(values[:,i].mean()),p05=float(quantiles[0,i]),median=float(quantiles[1,i]),
                p95=float(quantiles[2,i])) for i,n in enumerate(STAT_NAMES)})
