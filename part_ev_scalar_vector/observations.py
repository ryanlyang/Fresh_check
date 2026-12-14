"""Forward-local bounded observations; no graph is cached on a module."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

RECORD=ContextVar('scalar_vector_record',default=None)
PRECISION=ContextVar('scalar_vector_precision',default=None)
PHASE=ContextVar('scalar_vector_phase',default='forward')

def typed(name,value):
    target=PRECISION.get()
    if target is not None:target.setdefault(PHASE.get(),{}).setdefault(name,set()).add(str(value.dtype))
    return value

def finite(value,name):
    if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite scalar/vector '+name)
    return value

def observe(name,**values):
    target=RECORD.get()
    if target is None or PHASE.get()=='recompute':return
    with torch.no_grad():
        row=target.setdefault(name,{})
        for key,value in values.items():
            tensor=value.detach()
            if not bool(torch.isfinite(tensor).all()):raise FloatingPointError('Nonfinite health '+name+'.'+key)
            previous=row.get(key)
            row[key]=dict(minimum=min(float(tensor.min()),previous['minimum']) if previous else float(tensor.min()),
                          maximum=max(float(tensor.max()),previous['maximum']) if previous else float(tensor.max()),
                          count=tensor.numel()+(previous['count'] if previous else 0))


def saturation(multiplier):
    target=RECORD.get()
    if target is None or PHASE.get()=='recompute':return
    with torch.no_grad():
        row=target.setdefault('gate_saturation',dict(lower=0,upper=0,values=0))
        row['lower']+=int((multiplier<=.01).sum());row['upper']+=int((multiplier>=1.99).sum())
        row['values']+=multiplier.numel()

@contextmanager
def collect(enabled=True):
    value={} if enabled else None;token=RECORD.set(value)
    try:yield value
    finally:RECORD.reset(token)

def recomputation(*,precision=PRECISION,phase=PHASE):
    """Capture the precision recorder before checkpoint replay changes threads."""
    recorder=precision.get()
    @contextmanager
    def scope():
        phase_token=phase.set('recompute');precision_token=precision.set(recorder)
        try:
            with torch.profiler.record_function('scalar_vector.recompute'):yield
        finally:
            precision.reset(precision_token);phase.reset(phase_token)
    return scope()
