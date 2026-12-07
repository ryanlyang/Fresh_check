"""Scoped observations, never persistent live graphs or per-jet archives."""
from contextvars import ContextVar
from contextlib import contextmanager

OBSERVE=ContextVar('origin_tracking_observe',default=None)
PRECISION=ContextVar('origin_tracking_precision',default=None)


@contextmanager
def collect(enabled=True):
    result={}; token=OBSERVE.set(result if enabled else None)
    try: yield result
    finally: OBSERVE.reset(token)


def typed(name,tensor):
    row=PRECISION.get()
    if row is not None: row.setdefault(name,set()).add(str(tensor.dtype))
    return tensor


def record(values):
    row=OBSERVE.get()
    if row is None:return
    import torch
    for name,value in values.items():
        a=value.detach().float()
        row[name]=dict(min=float(a.min()),max=float(a.max()),mean=float(a.mean()))

