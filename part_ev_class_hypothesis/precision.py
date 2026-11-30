"""Observed precision with one named FP32 scorer exception, never a blanket waiver."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn

OBSERVATIONS=ContextVar('class_hypothesis_precision',default=None)
EXCEPTION='mod.class_hypothesis.score_output'
SENSITIVE={'scores','probabilities','contraction','pool','scorer_features','correction','pair_value',
    'source_edge','source_pre_norm','state_features','norm','query_residual'}
HALF_ELIGIBLE={'pair_value','source_edge','source_pre_norm'}

def observe(name,tensor):
    row=OBSERVATIONS.get()
    if row is not None:row['sensitive'].setdefault(name,set()).add(str(tensor.dtype))
    return tensor

@contextmanager
def audit_precision(model,*,expected_dtype):
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 master parameters required')
    row=dict(passed=False,expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},sensitive={},fp32_exception=EXCEPTION)
    handles=[];token=OBSERVATIONS.set(row)
    def hook(name):
        def callback(_m,_args,out):
            expected=torch.float32 if name==EXCEPTION else expected_dtype
            if out.dtype!=expected:raise ValueError('Observed precision mismatch: '+name+' '+str(out.dtype))
            row['observed_activations'][name]=str(out.dtype)
        return callback
    try:
        for n,m in model.named_modules():
            if isinstance(m,(nn.Linear,nn.Conv1d)):handles.append(m.register_forward_hook(hook(n)))
        yield row
        if not row['observed_activations']:raise ValueError('No native linears observed')
        if hasattr(model.mod,'class_hypothesis'):
            if set(row['sensitive'])!=SENSITIVE:raise ValueError('Missing sensitive precision observations')
            for n,types in row['sensitive'].items():
                want=str(expected_dtype) if n in HALF_ELIGIBLE else 'torch.float32'
                if types!={want}:raise ValueError('Sensitive precision mismatch: '+n)
            if EXCEPTION not in row['observed_activations']:raise ValueError('Scorer exception not observed')
        row['sensitive']={k:sorted(v) for k,v in row['sensitive'].items()};row['passed']=True
    finally:
        OBSERVATIONS.reset(token)
        for h in handles:h.remove()

def precision_ok(row,expected,*,candidate=False):
    if not isinstance(row,dict) or row.get('passed') is not True:return False
    if row.get('parameter_dtypes')!=['torch.float32'] or row.get('expected_activation_dtype')!=expected:return False
    observations=row.get('observed_activations',{})
    if not observations:return False
    if any(t!=('torch.float32' if n==EXCEPTION else expected) for n,t in observations.items()):return False
    if candidate:
        required={f'mod.class_hypothesis.stages.{i}.{n}' for i in range(2)
            for n in ('query','key','value','output','fc1','fc2')}
        required|={'mod.class_hypothesis.hidden',EXCEPTION}
        if not required<=observations.keys():return False
        expected_sensitive={n:[expected if n in HALF_ELIGIBLE else 'torch.float32'] for n in SENSITIVE}
        if row.get('sensitive')!=expected_sensitive:return False
    return True
