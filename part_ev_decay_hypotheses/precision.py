"""Observed half neural linears, named FP32 GRU/output and FP64 physics."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn
CURRENT=ContextVar('decay_precision',default=None)
OUTPUT='mod.decay_hypotheses.output'
GRU='mod.decay_hypotheses.core.gru'
DOUBLE={'physical','memberships','locality','descriptors','log_support'}
SINGLE={'slot_state','slot_scores','pool_scores','pool_statistics','fusion_features','correction'}

def observe(name,value):
    row=CURRENT.get()
    if row is not None:row['sensitive'].setdefault(name,set()).add(str(value.dtype))
    return value

@contextmanager
def audit_precision(model,*,expected_dtype):
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 master parameters required')
    row=dict(passed=False,parameter_dtypes=['torch.float32'],expected_activation_dtype=str(expected_dtype),
        observed_activations={},sensitive={},exceptions={OUTPUT:'torch.float32',GRU:'torch.float32'})
    token=CURRENT.set(row);handles=[]
    def hook(name):
        def run(m,args,out):
            wanted=torch.float32 if name in (OUTPUT,GRU) else expected_dtype
            if out.dtype!=wanted:raise ValueError('Precision mismatch: '+name+' '+str(out.dtype))
            row['observed_activations'][name]=str(out.dtype)
        return run
    try:
        for n,m in model.named_modules():
            if isinstance(m,(nn.Linear,nn.Conv1d,nn.GRUCell)):handles.append(m.register_forward_hook(hook(n)))
        yield row
        row['sensitive']={k:sorted(v) for k,v in row['sensitive'].items()};row['passed']=True
        if not precision_ok(row,str(expected_dtype),candidate=getattr(model,'study_architecture',None)=='decay'):
            row['passed']=False;raise ValueError('Missing named decay precision observations')
    finally:
        CURRENT.reset(token)
        for h in handles:h.remove()

def precision_ok(row,expected,*,candidate=False):
    if not isinstance(row,dict) or row.get('passed') is not True:return False
    if row.get('parameter_dtypes')!=['torch.float32'] or row.get('expected_activation_dtype')!=expected:return False
    a=row.get('observed_activations',{})
    if not a or any(t!=('torch.float32' if n in (OUTPUT,GRU) else expected) for n,t in a.items()):return False
    if candidate:
        if not {OUTPUT,GRU}<=a.keys() or row.get('exceptions')!={OUTPUT:'torch.float32',GRU:'torch.float32'}:return False
        required={f'mod.decay_hypotheses.{family}.{n}' for family in ('pair','nested','twopair') for n in ('input','output')}
        required|={f'mod.decay_hypotheses.pools.{f}.{n}' for f in ('pair','nested','twopair') for n in ('query','key','value')}
        required|={f'mod.decay_hypotheses.core.{n}' for n in ('query','key','value','fc1','fc2')}
        required|={'mod.decay_hypotheses.slot','mod.decay_hypotheses.hidden'}
        if not required<=a.keys():return False
        if row.get('sensitive')!={**{k:['torch.float64'] for k in DOUBLE},**{k:['torch.float32'] for k in SINGLE}}:return False
    return True
