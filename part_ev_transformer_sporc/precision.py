"""Source precision rules with autograd-worker phase attribution for DDP."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from .context import context

def source():return context().source('precision')

@contextmanager
def backward_phase():
    with source().backward_phase():yield

def observed_phase():
    return 'backward' if torch._C._current_autograd_node() is not None else source().PHASE.get()

class Operations(TorchDispatchMode):
    def __init__(self,row):super().__init__();self.row=row
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}));name=str(func);scope=source().SCOPE.get()
        if (any(x in name for x in ('aten.mm.','aten.addmm.','aten.bmm.','aten.convolution.',
                'aten._softmax.','aten.native_layer_norm.','linalg_solve'))
                or scope in ('code.transforms','code.revision') or scope.startswith(('refinement.','cayley.'))):
            tensors=[a for a in args if isinstance(a,torch.Tensor)]
            outputs=[out] if isinstance(out,torch.Tensor) else [a for a in out if isinstance(a,torch.Tensor)] if isinstance(out,(tuple,list)) else []
            if outputs and outputs[0].is_floating_point():
                key=observed_phase()+':'+scope+':'+name+':'+','.join(str(x.dtype) for x in tensors[:2])+':'+str(outputs[0].dtype)
                self.row['functional'][key]=self.row['functional'].get(key,0)+1
        return out

def candidate(model):
    return (hasattr(model,'stages') or getattr(model,'sparse_arm','control')!='control'
        or getattr(model,'mixed_arm','control')!='control' or getattr(model,'refinement_arm','control')!='control')

@contextmanager
def audit_precision(model,*,expected_dtype=torch.float32,gradient_buckets=()):
    native=source();inventory=native.linear_inventory(model)
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 master parameters required')
    row=dict(expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},functional={},passed=False,
        fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        gradient_buckets=list(gradient_buckets))
    handles=[]
    def hook(name,attention=False):
        def record(_module,_inputs,out):
            value=out[0] if attention else out
            row['observed_activations'][name]=str(value.dtype)
            if value.dtype!=expected_dtype:raise ValueError('Learned activation precision: '+name)
        return record
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):handles.append(module.register_forward_hook(hook(name)))
            elif isinstance(module,nn.MultiheadAttention) and context().C.METHOD=='measurement_axial':
                handles.append(module.register_forward_hook(hook(name+'.out_proj',True)))
        with Operations(row):yield row
        validate(row,str(expected_dtype),inventory=inventory,candidate=candidate(model),
            backward=any(k.startswith('backward:') for k in row['functional']))
        row['passed']=True
    finally:
        for handle in handles:handle.remove()

def validate(row,dtype,**kwargs):
    buckets=row.get('gradient_buckets',[])
    total=context().C.COUNTS['candidate' if kwargs.get('candidate',True) else 'control']
    if buckets and (any(type(n) is not int or n<1 for n in buckets) or sum(buckets)!=total):raise ValueError('Actual DDP bucket coverage changed')
    return source().validate(row,dtype,**kwargs)

def bucket_inventory(model,world):
    if world==1:return ()
    if not isinstance(model,nn.parallel.DistributedDataParallel):raise ValueError('Actual DDP model required')
    log=model._get_ddp_logging_data();raw=log.get('rebuilt_bucket_sizes') or log.get('bucket_sizes')
    if not isinstance(raw,str):raise ValueError('Missing DDP bucket sizes')
    sizes=[int(x.strip()) for x in raw.split(',')]
    total=sum(p.numel() for p in model.module.parameters())
    if any(n<=0 or n%4 for n in sizes) or sum(sizes)!=4*total:raise ValueError('DDP bucket coverage differs from FP32 parameters')
    return tuple(n//4 for n in sizes)

def inventory(model):return source().linear_inventory(model)
