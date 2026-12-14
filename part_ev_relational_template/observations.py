"""Forward-local bounded health and dtype observations, without retained graphs."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

RECORD=ContextVar('relational_template_record',default=None)
PRECISION=ContextVar('relational_template_precision',default=None)
PHASE=ContextVar('relational_template_phase',default='forward')
RAW=ContextVar('relational_template_raw_diagnostic',default=None)

def real_dtype(value):return torch.float64 if value.dtype==torch.float64 else torch.float32
def finite(value,name):
    if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite relational-template '+name)
    return value

def typed(name,value):
    target=PRECISION.get()
    if target is not None:
        target.setdefault('sensitive',{}).setdefault(PHASE.get(),{}).setdefault(name,set()).add(str(value.dtype))
        target.setdefault('shapes',{}).setdefault(PHASE.get(),{}).setdefault(name,set()).add(tuple(value.shape))
    return value

def target():
    row=RECORD.get()
    if row is None or PHASE.get()=='recompute':return None
    return row

def observe(group,**values):
    row=target()
    if row is None:return
    with torch.no_grad():
        out=row.setdefault(group,{})
        for name,x in values.items():
            x=x.detach();finite(x,'health '+group+'.'+name)
            if not x.numel():raise ValueError('Empty health observation')
            old=out.get(name)
            out[name]=dict(minimum=min(float(x.min()),old['minimum']) if old else float(x.min()),
                maximum=max(float(x.max()),old['maximum']) if old else float(x.max()),count=x.numel()+(old['count'] if old else 0))

def threshold(name,value,*,low,high=None):
    row=target()
    if row is None:return
    with torch.no_grad():
        x=value.detach().double().flatten()
        selected=x.abs()<=low if high is None else (x<low)|(x>high)
        old=row.setdefault(name,dict(count=0,population=0,examples=[]))
        old['count']+=int(selected.sum());old['population']+=x.numel()
        old['examples']=(old['examples']+x[selected][:4].cpu().tolist())[:4]
        raw=RAW.get()
        if raw is not None:
            raw[name]=value.detach().cpu().numpy().copy()

@contextmanager
def collect(enabled=True):
    row={} if enabled else None;token=RECORD.set(row)
    try:yield row
    finally:RECORD.reset(token)

@contextmanager
def raw_capture(sink=None):
    """Bounded closed-fixture comparison scratch; never serialized in a restart."""
    value={} if sink is None else sink;token=RAW.set(value)
    try:yield value
    finally:RAW.reset(token)

def recomputation(*,precision=PRECISION,phase=PHASE):
    """Capture the observer at checkpoint creation, before an autograd thread hop.

    Only the precision recorder is propagated. Health/raw observations remain
    excluded during recomputation. Explicit variables also let isolated audit
    diagnostics use this observer with an unchanged old snapshot's ContextVars.
    """
    recorder=precision.get()
    @contextmanager
    def scope():
        phase_token=phase.set('recompute');precision_token=precision.set(recorder)
        try:
            with torch.profiler.record_function('relational.recompute'):yield
        finally:
            precision.reset(precision_token);phase.reset(phase_token)
    return scope()
