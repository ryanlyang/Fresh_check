"""Observe native/QKV AMP and six explicitly named FP32 output exceptions."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn
OBSERVATIONS=ContextVar('depth_routing_precision',default=None)
EXCEPTIONS={f'mod.depth_routing.consumers.{i}.output' for i in range(6)}
SENSITIVE={'norm','keys','values','queries','scores','probabilities','mixture','correction','residual'}
HALF_ELIGIBLE={'keys','values','queries'}

def observe(name,value):
    row=OBSERVATIONS.get()
    if row is not None and name!='native_hidden':row['sensitive'].setdefault(name,set()).add(str(value.dtype))
    return value

def hidden(before,after):
    row=OBSERVATIONS.get()
    if row is not None:row['hidden_dtype_pairs'].append([str(before.dtype),str(after.dtype)])

@contextmanager
def audit_precision(model,*,expected_dtype):
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 masters required')
    row=dict(passed=False,expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},sensitive={},hidden_dtype_pairs=[],fp32_exceptions=sorted(EXCEPTIONS))
    handles=[];token=OBSERVATIONS.set(row)
    def hook(name):
        def callback(_module,_args,value):
            want=torch.float32 if name in EXCEPTIONS else expected_dtype
            if value.dtype!=want:raise ValueError('Observed precision mismatch: '+name+' '+str(value.dtype))
            row['observed_activations'][name]=str(value.dtype)
        return callback
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):handles.append(module.register_forward_hook(hook(name)))
        yield row
        row['sensitive']={k:sorted(v) for k,v in row['sensitive'].items()}
        row['passed']=True
        if not precision_ok(row,str(expected_dtype),candidate=hasattr(model.mod,'depth_routing')):
            raise ValueError('Incomplete native/routing precision observations')
    finally:
        OBSERVATIONS.reset(token)
        for h in handles:h.remove()

def precision_ok(row,expected,*,candidate=False):
    if not isinstance(row,dict) or row.get('passed') is not True:return False
    if row.get('parameter_dtypes')!=['torch.float32'] or row.get('expected_activation_dtype')!=expected:return False
    seen=row.get('observed_activations',{})
    if not seen or any(t!=('torch.float32' if n in EXCEPTIONS else expected) for n,t in seen.items()):return False
    if candidate:
        required={f'mod.depth_routing.consumers.{i}.{s}' for i in range(6) for s in ('query','output')}
        required|={'mod.depth_routing.source.key','mod.depth_routing.source.value'}
        sensitive={n:[expected if n in HALF_ELIGIBLE else 'torch.float32'] for n in SENSITIVE}
        pairs=row.get('hidden_dtype_pairs',[])
        if (not required<=seen.keys() or row.get('sensitive')!=sensitive or not pairs
                or len(pairs)%6 or any(a!=b or a not in ('torch.float16','torch.float32') for a,b in pairs)
                or row.get('fp32_exceptions')!=sorted(EXCEPTIONS)):return False
    return True
