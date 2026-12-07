"""Scoped, detached summaries only; never a persistent pair/role bank."""
from contextlib import contextmanager
from contextvars import ContextVar

OBSERVE=ContextVar('manybody_observe',default=None)
PRECISION=ContextVar('manybody_precision',default=None)

@contextmanager
def collect(enabled=True):
    result={};token=OBSERVE.set(result if enabled else None)
    try:yield result
    finally:OBSERVE.reset(token)

def typed(kind,tensor,block):
    row=PRECISION.get()
    if row is not None:row.setdefault(block+'.'+kind,set()).add(str(tensor.dtype))
    return tensor

def record(block,flags,statistics):
    row=OBSERVE.get()
    if row is None:return
    # Aggregate tiles without keeping per-jet arrays or graph-connected tensors.
    current=row.setdefault(block,dict(tiles=0,healthy=True,statistics={}))
    current['tiles']+=1;current['healthy']=current['healthy'] and bool(flags.detach().all())
    for name,tensor in statistics.items():
        value=tensor.detach().float();entry=current['statistics'].setdefault(name,dict(min=None,max=None,sum=0.,count=0))
        low,high,total=float(value.min()),float(value.max()),float(value.sum())
        entry['min']=low if entry['min'] is None else min(low,entry['min'])
        entry['max']=high if entry['max'] is None else max(high,entry['max'])
        entry['sum']+=total;entry['count']+=value.numel()
