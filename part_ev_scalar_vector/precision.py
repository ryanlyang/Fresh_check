"""Observed module, functional GEMM, backward and checkpoint dtype evidence."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from part_ev_scalar_vector.attention import VectorLinear
from part_ev_scalar_vector.observations import PRECISION,PHASE

SENSITIVE={'minkowski','observer_norm','scalar_norm','vector_norm','vector_linear',
           'attention_logits','softmax','attention_values','contraction','gate','residual','readout'}
CURRENT=ContextVar('scalar_vector_current_audit',default=None)

def observed_phase():
    """Autograd workers need not inherit the caller's Python ContextVars."""
    phase=PHASE.get()
    if phase=='recompute':return phase
    return 'backward' if torch._C._current_autograd_node() is not None else phase

@contextmanager
def backward_phase():
    token=PHASE.set('backward')
    try:yield
    finally:PHASE.reset(token)

@contextmanager
def audit_precision(model,*,expected_dtype):
    if not callable(getattr(torch._C,'_current_autograd_node',None)):raise ValueError('Actual autograd-node phase support required')
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 masters required')
    vector={n for n,m in model.named_modules() if isinstance(m,VectorLinear)}
    expected_names={n for n,m in model.named_modules() if isinstance(m,(nn.Linear,nn.Conv1d))}
    names={id(m.weight):n for n,m in model.named_modules() if isinstance(m,nn.Linear)}
    observed={};sensitive={};kernels={};handles=[]
    row=dict(passed=False,expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations=observed,vector_linears=sorted(vector),sensitive=sensitive,kernels=kernels)
    def record(name,result):
        wanted=torch.float32 if name in vector else expected_dtype
        observed.setdefault(observed_phase(),{})[name]=str(result.dtype)
        if result.dtype!=wanted:raise ValueError('Observed linear precision mismatch: '+name)
    class Linears(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None):
            kw={} if kwargs is None else kwargs;result=func(*args,**kw)
            if func is F.linear:
                name=names.get(id(args[1] if len(args)>1 else kw['weight']))
                if name is not None:record(name,result)
            elif func is F.multi_head_attention_forward:
                name=names.get(id(args[11] if len(args)>11 else kw['out_proj_weight']))
                if name is not None:record(name,result[0])
            return result
    class Kernels(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**({} if kwargs is None else kwargs))
            if str(func) in ('aten.mm.default','aten.addmm.default','aten.bmm.default'):
                key=str(func)+':'+','.join(str(x.dtype) for x in args if isinstance(x,torch.Tensor))+'->'+str(result.dtype)
                phase=kernels.setdefault(observed_phase(),{});phase[key]=phase.get(key,0)+1
            return result
    token=PRECISION.set(sensitive);active=CURRENT.set(row)
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):
                handles.append(module.register_forward_hook(lambda _m,_a,value,n=name:record(n,value)))
        with Linears(),Kernels():yield row
        if set(observed.get('forward',{}))!=expected_names:raise ValueError('Incomplete forward linear inventory')
        if vector:
            forward=sensitive.get('forward',{})
            if not SENSITIVE<=set(forward):raise ValueError('Missing sensitive forward precision')
            if any(forward[k]!={'torch.float32'} for k in SENSITIVE):raise ValueError('Sensitive FP32 operation mismatch')
            if forward.get('input_scale')!={'torch.float64'} or forward.get('input_mean')!={'torch.float64'}:
                raise ValueError('Input conditioning did not execute FP64')
        row['sensitive']={phase:{k:sorted(v) for k,v in kinds.items()} for phase,kinds in sensitive.items()}
        row['passed']=True
    finally:
        for handle in handles:handle.remove()
        PRECISION.reset(token);CURRENT.reset(active)

def validate(row,expected,*,candidate,inventory=None,backward=False):
    if row.get('passed') is not True or row.get('expected_activation_dtype')!=expected or row.get('parameter_dtypes')!=['torch.float32']:
        raise ValueError('Invalid observed precision evidence')
    acts=row.get('observed_activations',{});vectors=set(row.get('vector_linears',[]))
    if inventory is not None and set(acts.get('forward',{}))!=set(inventory):raise ValueError('Observed inventory differs')
    if not acts.get('forward'):raise ValueError('Missing observed linears')
    for phase,entries in acts.items():
        if any(value!=('torch.float32' if name in vectors else expected) for name,value in entries.items()):
            raise ValueError('Observed activation dtype changed')
    if candidate:
        sens=row.get('sensitive',{}).get('forward',{})
        if not vectors or not SENSITIVE<=set(sens) or any(sens[k]!=['torch.float32'] for k in SENSITIVE):
            raise ValueError('Incomplete scalar/vector sensitive precision')
        if any(sens.get(k)!=['torch.float64'] for k in ('input_scale','input_mean')):raise ValueError('Missing FP64 input reductions')
    if backward:
        if not row.get('kernels',{}).get('backward'):raise ValueError('No actual backward GEMMs observed')
        if candidate and not row.get('kernels',{}).get('recompute'):raise ValueError('No checkpoint recomputation observed')
        if candidate:
            sensitive=row.get('sensitive',{}).get('recompute',{})
            if any(sensitive.get(k)!=['torch.float32'] for k in SENSITIVE-{'readout'}):
                raise ValueError('Missing sensitive recomputation precision')
        if candidate and expected=='torch.float16':
            for phase in ('forward','backward','recompute'):
                keys=row.get('kernels',{}).get(phase,{})
                if any(type(count) is not int or count<=0 for count in keys.values()):raise ValueError('Invalid observed kernel counts')
                if not any(key.endswith('->torch.float16') for key in keys) or not any(key.endswith('->torch.float32') for key in keys):
                    raise ValueError('Missing actual mixed scalar/vector GEMMs in '+phase)
