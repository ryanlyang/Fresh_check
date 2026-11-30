"""Four named FP32 output linears; native P0 dtype is measured, never assumed."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn

CURRENT=ContextVar('transport_precision',default=None)
EXCEPTIONS={f'mod.blocks.{i}.attn.attention.transport.output' for i in (4,5,6,7)}
SENSITIVE={'budget_context','budget','solver','mixture','native_P0','mixed_native','dropout'}

def observe(name,tensor):
    row=CURRENT.get()
    if row is not None:row['sensitive'].setdefault(name,set()).add(str(tensor.dtype))
    return tensor

@contextmanager
def audit_precision(model,*,expected_dtype):
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 master parameters required')
    row=dict(passed=False,parameter_dtypes=['torch.float32'],expected_activation_dtype=str(expected_dtype),
        observed_activations={},sensitive={},fp32_exceptions=sorted(EXCEPTIONS))
    token=CURRENT.set(row);handles=[]
    def hook(name):
        def run(m,args,out):
            want=torch.float32 if name in EXCEPTIONS else expected_dtype
            if out.dtype!=want:raise ValueError('Precision mismatch: '+name+' '+str(out.dtype))
            row['observed_activations'][name]=str(out.dtype)
        return run
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):handles.append(module.register_forward_hook(hook(name)))
        yield row
        row['sensitive']={k:sorted(v) for k,v in row['sensitive'].items()}
        row['passed']=True
        if not precision_ok(row,str(expected_dtype),candidate=getattr(model,'study_architecture',None)=='transport'):
            row['passed']=False;raise ValueError('Missing/native-sensitive precision evidence')
    finally:
        CURRENT.reset(token)
        for h in handles:h.remove()

def precision_ok(row,expected,*,candidate=False):
    if not isinstance(row,dict) or row.get('passed') is not True:return False
    if row.get('parameter_dtypes')!=['torch.float32'] or row.get('expected_activation_dtype')!=expected:return False
    acts=row.get('observed_activations',{})
    if not acts or any(t!=('torch.float32' if n in EXCEPTIONS else expected) for n,t in acts.items()):return False
    if candidate:
        if not EXCEPTIONS<=acts.keys() or row.get('fp32_exceptions')!=sorted(EXCEPTIONS):return False
        s=row.get('sensitive',{})
        if set(s)!=SENSITIVE:return False
        if any(s[k]!=['torch.float32'] for k in SENSITIVE-{'native_P0','mixed_native','dropout'}):return False
        if s['native_P0'] not in (['torch.float16'],['torch.float32']):return False
        if s['native_P0']!=s['mixed_native'] or s['native_P0']!=s['dropout']:return False
        if expected=='torch.float32' and s['native_P0']!=['torch.float32']:return False
    return True
