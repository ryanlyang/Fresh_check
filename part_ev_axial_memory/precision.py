"""Mode-aware observation, retaining original dtype and actual-backward rules."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from .runtime import validate_precision

@contextmanager
def audit(c,model,mode,*,expected_dtype):
    native=c.source('precision');inventory=native.linear_inventory(model)
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 master parameters required')
    row=dict(expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},functional={},passed=False,
        fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)
    class Operations(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            out=func(*args,**(kwargs or {}));name=str(func)
            if any(x in name for x in ('aten.mm.','aten.addmm.','aten.bmm.','aten.convolution.','aten._softmax.','aten.native_layer_norm.')):
                tensors=[a for a in args if isinstance(a,torch.Tensor)]
                outputs=[out] if isinstance(out,torch.Tensor) else [a for a in out if isinstance(a,torch.Tensor)] if isinstance(out,(tuple,list)) else []
                if outputs and outputs[0].is_floating_point():
                    phase='backward' if torch._C._current_autograd_node() is not None else native.PHASE.get()
                    key=phase+':'+native.SCOPE.get()+':'+name+':'+','.join(str(t.dtype) for t in tensors[:2])+':'+str(outputs[0].dtype)
                    row['functional'][key]=row['functional'].get(key,0)+1
            return out
    handles=[]
    def hook(name,attention=False):
        def record(_m,_i,out):
            value=out[0] if attention else out;row['observed_activations'][name]=str(value.dtype)
            if value.dtype!=expected_dtype:raise ValueError('Learned activation precision: '+name)
        return record
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):handles.append(module.register_forward_hook(hook(name)))
            elif isinstance(module,nn.MultiheadAttention):handles.append(module.register_forward_hook(hook(name+'.out_proj',True)))
        with Operations():yield row
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not row['fp16_reduced_precision_reduction']:raise ValueError('Reduction backend changed during audit')
        validate_precision(c,row,str(expected_dtype),inventory,mode);row['passed']=True
    finally:
        for handle in handles:handle.remove()
