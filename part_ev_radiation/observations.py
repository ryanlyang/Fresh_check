"""Scoped observations, never persistent live graphs or per-jet archives."""
from contextvars import ContextVar
from contextlib import contextmanager

OBSERVE=ContextVar('radiation_observe',default=None)
PRECISION=ContextVar('radiation_precision',default=None)
HEALTH=ContextVar('radiation_health',default=None)


@contextmanager
def physical_health():
    row=dict(events=0,input_lifts=0,composite_lifts=0,direction_failures=0,active_axes=0,supported_pairs=0)
    token=HEALTH.set(row)
    try:yield row
    finally:HEALTH.reset(token)


def record_health(g,axes,gate):
    row=HEALTH.get()
    if row is None:return
    import torch
    values=torch.stack((g['n'].new_tensor(len(g['n'])),g['lifted'].sum(),axes['lifts'].sum(),
                        axes['direction_failures'].sum(),axes['active'].sum(),(gate>0).sum()))
    for key,value in zip(row,values.detach().cpu().tolist()):row[key]+=int(value)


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


