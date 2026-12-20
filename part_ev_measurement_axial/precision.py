"""Observed module AND functional contractions, including backward/recomputation."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

PHASE=ContextVar('axial_precision_phase',default='forward')
SCOPE=ContextVar('axial_precision_scope',default='ordinary')

def observed_phase():
    """An autograd worker may have a fresh Python context during recomputation."""
    if torch._C._current_autograd_node() is not None:
        return 'backward'
    return PHASE.get()

@contextmanager
def scope(name):
    token=SCOPE.set(name)
    try:yield
    finally:SCOPE.reset(token)

@contextmanager
def backward_phase():
    token=PHASE.set('backward')
    try:yield
    finally:PHASE.reset(token)

def linear_inventory(model):
    return {n:dict(kind=type(m).__name__,weight=list(m.weight.shape)) for n,m in model.named_modules() if isinstance(m,(nn.Linear,nn.Conv1d))}

class Operations(TorchDispatchMode):
    def __init__(self,row):super().__init__();self.row=row
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        result=func(*args,**(kwargs or {}))
        name=str(func)
        if any(x in name for x in ('aten.mm.','aten.addmm.','aten.bmm.','aten.convolution.','aten._softmax.','aten.native_layer_norm.')):
            tensors=[a for a in args if isinstance(a,torch.Tensor)]
            outputs=[result] if isinstance(result,torch.Tensor) else [v for v in result if isinstance(v,torch.Tensor)]
            key=observed_phase()+':'+SCOPE.get()+':'+name+':'+','.join(str(t.dtype) for t in tensors[:2])+':'+','.join(str(t.dtype) for t in outputs[:1])
            self.row['functional'][key]=self.row['functional'].get(key,0)+1
        return result

@contextmanager
def audit_precision(model,*,expected_dtype=torch.float32):
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 master inventory required')
    row=dict(expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
             observed_activations={},functional={},passed=False,
             fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    handles=[]
    def hook(name,*,attention=False):
        def observed(module,inputs,output):
            # Native MultiheadAttention uses out_proj.weight functionally. Its
            # first return value is the projected output, reshaped for the caller.
            activation=output[0] if attention else output
            row['observed_activations'][name]=str(activation.dtype)
            if activation.dtype!=expected_dtype:
                raise ValueError(f'Learned GEMM precision: {name} expected {expected_dtype}, observed {activation.dtype}')
        return observed
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):handles.append(module.register_forward_hook(hook(name)))
            elif type(module) is nn.MultiheadAttention:
                projection=(name+'.' if name else '')+'out_proj'
                handles.append(module.register_forward_hook(hook(projection,attention=True)))
        with Operations(row):yield row
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction!=row['fp16_reduced_precision_reduction']:raise ValueError('Backend reduction policy changed during audit')
        validate(row,str(expected_dtype),inventory=linear_inventory(model),candidate=hasattr(model,'stages'))
        row['passed']=True
    finally:
        for handle in handles:handle.remove()

def validate(row,dtype,*,candidate=True,inventory=None,backward=False):
    if row.get('parameter_dtypes')!=['torch.float32'] or row.get('expected_activation_dtype')!=dtype:
        raise ValueError('Wrong master/activation precision policy')
    if row.get('fp16_reduced_precision_reduction') is not True:raise ValueError('Native FP16 reduction policy changed')
    seen=row.get('observed_activations',{})
    if not seen or any(v!=dtype for v in seen.values()):raise ValueError('Missing/wrong learned activation observations')
    if inventory is not None:
        needed=set(inventory)
        if set(seen)!=needed:
            missing=sorted(needed-set(seen));unexpected=sorted(set(seen)-needed)
            raise ValueError(f'Incomplete learned module dtype inventory: missing={missing}, unexpected={unexpected}')
    operations=row.get('functional',{})
    if any(type(count) is not int or count<1 for count in operations.values()):
        raise ValueError('Invalid precision operation count')
    if not operations or not any('bmm' in k or '.mm.' in k for k in operations):raise ValueError('Functional contractions unobserved')
    if backward and not any(k.startswith('backward:') for k in operations):raise ValueError('Backward/recompute precision unobserved')
    if candidate:
        required={'axial.qk','axial.softmax','axial.value','axial.pair_reduce','axial.message_projection','axial.norm'}
        for scope_name in required:
            records=[k for k in operations if k.startswith('forward:'+scope_name+':')]
            if not records:raise ValueError('Unobserved new precision scope: '+scope_name)
            expected='torch.float32' if scope_name in {'axial.softmax','axial.pair_reduce','axial.norm'} else dtype
            if any(k.rsplit(':',1)[-1]!=expected for k in records):raise ValueError('Scoped functional output dtype: '+scope_name)
        if backward and not any(k.startswith('backward:axial.qk:') for k in operations):raise ValueError('Axial checkpoint recomputation unobserved')

def inventory(model):return linear_inventory(model)
