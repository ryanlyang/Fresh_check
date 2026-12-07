"""Scoped small observations; no graphs survive in model diagnostic state."""
from contextvars import ContextVar
from contextlib import contextmanager
from .config import COUNT_KEYS,POLICY
PRECISION=ContextVar('frames_precision',default=None)
DIAGNOSTICS=ContextVar('frames_diagnostics',default=None)
COUNTERS=ContextVar('frames_counters',default=None)

def observe(name,*values):
    current=PRECISION.get()
    if current is not None:current.setdefault(name,set()).update(str(v.dtype) for v in values)

@contextmanager
def collect(enabled=False):
    row={};token=DIAGNOSTICS.set(row if enabled else None)
    try:yield row
    finally:DIAGNOSTICS.reset(token)

def record(name,row):
    current=DIAGNOSTICS.get()
    if current is not None:current[name]=row

def empty_counts():return {k:0 for k in COUNT_KEYS}

def add_counts(a,b):
    if set(a)!=set(COUNT_KEYS) or set(b)!=set(COUNT_KEYS) or any(type(x) is not int or x<0 for x in (*a.values(),*b.values())):
        raise ValueError('Incomplete/noninteger physical counters')
    result={k:a[k]+b[k] for k in COUNT_KEYS}
    if any(result[k]>result['jets'] for k in ('unsupported','inactive','singleton','zero_energy')):raise ValueError('Impossible physical jet counts')
    return result

def supported(counts):return counts['unsupported']<=POLICY['max_unsupported_fraction']*counts['jets']

@contextmanager
def count_scope():
    row={};token=COUNTERS.set(row)
    try:yield row
    finally:COUNTERS.reset(token)

def counts_from(row,batch,*,candidate=True):
    if not candidate:return dict(empty_counts(),jets=batch)
    if set(row)!=set(COUNT_KEYS):raise ValueError('Missing physical forward counters')
    import torch
    values=torch.stack([row[k].detach().to(torch.int64) for k in COUNT_KEYS]).cpu().tolist()
    result=dict(zip(COUNT_KEYS,values))
    if result['jets']!=batch:raise ValueError('Physical event accounting differs')
    return add_counts(empty_counts(),result)
