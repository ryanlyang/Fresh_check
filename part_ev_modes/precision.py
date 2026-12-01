"""Observe whole-head FP32 operations, not merely cast final logits."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn

OBSERVATIONS=ContextVar('multimode_precision',default=None)
SENSITIVE={'features','feature_norm','prototype_norm','similarities','scale','scores','logmeanexp','logits'}

def observe(name,value):
    row=OBSERVATIONS.get()
    if row is not None:row['sensitive'].setdefault(name,set()).add(str(value.dtype))
    return value

@contextmanager
def audit_precision(model,*,expected_dtype):
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 masters required')
    row=dict(passed=False,expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},sensitive={},fp32_exceptions=['whole_mod.fc'] if hasattr(model.mod.fc,'prototypes') else [])
    token=OBSERVATIONS.set(row);handles=[]
    def hook(name):
        def callback(m,args,value):
            if value.dtype!=expected_dtype:raise ValueError('Native precision mismatch: '+name)
            row['observed_activations'][name]=str(value.dtype)
        return callback
    try:
        for name,m in model.named_modules():
            if isinstance(m,(nn.Linear,nn.Conv1d)):handles.append(m.register_forward_hook(hook(name)))
        yield row
        row['sensitive']={k:sorted(v) for k,v in row['sensitive'].items()};row['passed']=True
        if not precision_ok(row,str(expected_dtype),candidate=hasattr(model.mod.fc,'prototypes')):
            raise ValueError('Incomplete native/whole-head precision evidence')
    finally:
        OBSERVATIONS.reset(token)
        for h in handles:h.remove()

def precision_ok(row,expected,*,candidate=False):
    if not isinstance(row,dict) or row.get('passed') is not True:return False
    if row.get('parameter_dtypes')!=['torch.float32'] or row.get('expected_activation_dtype')!=expected:return False
    seen=row.get('observed_activations',{})
    if not seen or any(t!=expected for t in seen.values()):return False
    if candidate:
        return row.get('sensitive')=={k:['torch.float32'] for k in SENSITIVE} and row.get('fp32_exceptions')==['whole_mod.fc']
    return row.get('sensitive')=={} and row.get('fp32_exceptions')==[]
