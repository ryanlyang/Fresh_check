"""Observed native AMP with two precisely named FP32 output exceptions."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from .observations import PRECISION

EXCEPTIONS={f'mod.adaptive_regression.{s}.output' for s in ('after4','after6')}
SENSITIVE={'norm','ridge','gram','cholesky','rhs','solve','prediction','innovation',
           'fusion_features','correction'}

@contextmanager
def audit_precision(model,*,expected_dtype):
    if {p.dtype for p in model.parameters()}!={torch.float32}:
        raise ValueError('FP32 master parameters required')
    observations={};sensitive={};token=PRECISION.set(sensitive);handles=[]
    row=dict(passed=False,expected_activation_dtype=str(expected_dtype),
             parameter_dtypes=['torch.float32'],observed_activations=observations,
             sensitive=sensitive,fp32_exceptions=sorted(EXCEPTIONS))
    def hook(name):
        def call(_module,_args,value):
            expected=torch.float32 if name in EXCEPTIONS else expected_dtype
            observations[name]=str(value.dtype)
            if value.dtype!=expected: raise ValueError('Observed precision mismatch: '+name)
        return call
    # Native MHA calls F.linear(out, out_proj.weight, ...), not
    # out_proj.forward. Observe those actual operators as well; do not erase
    # them from the expected inventory or monkeypatch global torch functions.
    linear_weights={id(module.weight):name for name,module in model.named_modules() if isinstance(module,nn.Linear)}
    class FunctionalLinears(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None):
            kwargs={} if kwargs is None else kwargs
            result=func(*args,**kwargs)
            if func is F.linear:
                weight=args[1] if len(args)>1 else kwargs.get('weight')
                name=linear_weights.get(id(weight))
                if name is not None:hook(name)(None,None,result)
            elif func is F.multi_head_attention_forward:
                # handle_torch_function suspends this mode inside native MHA.
                # Its first result is the output projection followed only by
                # shape changes, not an activation or precision conversion.
                weight=args[11] if len(args)>11 else kwargs.get('out_proj_weight')
                name=linear_weights.get(id(weight))
                if name is not None:hook(name)(None,None,result[0])
            return result
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):
                handles.append(module.register_forward_hook(hook(name)))
        with FunctionalLinears():yield row
        if not observations: raise ValueError('No linears observed')
        if hasattr(model.mod,'adaptive_regression'):
            if not EXCEPTIONS<=set(observations) or set(sensitive)!=SENSITIVE:
                raise ValueError('Missing candidate precision coverage')
            if any(v!={'torch.float32'} for v in sensitive.values()):
                raise ValueError('Sensitive regression operation not FP32')
        row['sensitive']={k:sorted(v) for k,v in sensitive.items()};row['passed']=True
    finally:
        for handle in handles:handle.remove()
        PRECISION.reset(token)

def validate(row,expected,*,candidate):
    if (row.get('passed') is not True or row.get('parameter_dtypes')!=['torch.float32']
            or row.get('expected_activation_dtype')!=expected or not row.get('observed_activations')):
        raise ValueError('Invalid precision evidence')
    acts=row['observed_activations']
    if any(v!=('torch.float32' if n in EXCEPTIONS else expected) for n,v in acts.items()):
        raise ValueError('Precision evidence mismatch')
    if candidate:
        required={f'mod.adaptive_regression.{s}.{n}' for s in ('after4','after6')
                  for n in ('key_hidden','key_out','value_hidden','value_out','weight_score','fusion','output')}
        if not required<=set(acts) or row.get('sensitive')!={k:['torch.float32'] for k in SENSITIVE}:
            raise ValueError('Incomplete regression dtype observations')
