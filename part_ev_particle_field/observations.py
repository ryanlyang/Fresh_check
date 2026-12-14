"""Forward-local bounded health and dtype observations, without retained graphs."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

RECORD=ContextVar('particle_field_record',default=None)
PRECISION=ContextVar('particle_field_precision',default=None)
PHASE=ContextVar('particle_field_phase',default='forward')
BLOCK=ContextVar('particle_field_block',default=None)
RAW=ContextVar('particle_field_raw_diagnostic',default=None)

def real_dtype(value):return torch.float64 if value.dtype==torch.float64 else torch.float32
def finite(value,name):
    if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite particle-field '+name)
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
    index=BLOCK.get()
    return row if index is None else row.setdefault('blocks',{}).setdefault(str(index),{})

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
        x=value.detach().to(torch.float32).double().flatten()
        selected=x.abs()<=low if high is None else (x<low)|(x>high)
        old=row.setdefault(name,dict(count=0,population=0,examples=[]))
        old['count']+=int(selected.sum());old['population']+=x.numel()
        old['examples']=(old['examples']+x[selected][:4].cpu().tolist())[:4]
        raw=RAW.get()
        if raw is not None:
            prefix='' if BLOCK.get() is None else 'blocks.'+str(BLOCK.get())+'.'
            raw[prefix+name]=value.detach().to(torch.float32).cpu().numpy().copy()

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

@contextmanager
def block_scope(index):
    token=BLOCK.set(index)
    try:yield
    finally:BLOCK.reset(token)

def recomputation(*,precision=PRECISION,phase=PHASE):
    """Capture the precision recorder before checkpoint replay changes threads."""
    recorder=precision.get()
    @contextmanager
    def scope():
        phase_token=phase.set('recompute');precision_token=precision.set(recorder)
        try:
            with torch.profiler.record_function('particle_field.recompute'):yield
        finally:
            precision.reset(precision_token);phase.reset(phase_token)
    return scope()
