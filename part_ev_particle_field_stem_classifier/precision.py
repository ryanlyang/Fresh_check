"""Observed linear/GELU, sensitive-operation, shape and actual GEMM evidence."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from .observations import PRECISION,PHASE
from .precision_policy import PROFILE,VERSION
from .model import ParticleFieldStemClassifierTransformer,ScopedFP32Linear

FP32_MAPS={'embed1','embed2','classifier1','classifier2'}
INFERENCE_PROOF_SCHEMA='particle_field_inference_precision_per_forward_v1'

def neural_dtype(name,expected,candidate):
    return torch.float32 if candidate and name in FP32_MAPS else expected

SENSITIVE={'rms','sigmoid','measures','energy_denominator','statistics','values','coefficients','filter_rank','filter_response',
    'filtered_coefficients','field_return','local_contrast','glu','residual','pool','basis'}
DOUBLE={'eta_compactification','phi_modular','energy_total','local_geometry','input_asinh','amplitude_logs'}
RECOMPUTE=(SENSITIVE-{'pool','basis'})|{'amplitude_logs'}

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
    candidate=hasattr(model,'eta_modes');modules={n:m for n,m in model.named_modules() if isinstance(m,(nn.Linear,nn.Conv1d))}
    names={id(m.weight):n for n,m in modules.items() if isinstance(m,nn.Linear)}
    row=dict(passed=False,candidate=candidate,expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},gelus={},sensitive={},shapes={},kernels={},largest={},
        training_precision_profile=PROFILE if candidate else None,linear_gemms={})
    if candidate:
        if (not isinstance(model,ParticleFieldStemClassifierTransformer) or getattr(model,'training_precision_profile',None)!=VERSION
                or any(type(getattr(model,n)) is not ScopedFP32Linear for n in FP32_MAPS)):
            raise ValueError('Actual Tigris stem/classifier-profile model required')
        model.validate_buffers()
    handles=[];last=[None];stack=[]
    def record(name,value):
        row['observed_activations'].setdefault(observed_phase(),{})[name]=str(value.dtype);last[0]=name
        if value.dtype!=neural_dtype(name,expected_dtype,candidate):raise ValueError('Observed linear precision mismatch: '+name)
    class Linears(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None):
            kw={} if kwargs is None else kwargs;result=func(*args,**kw)
            if func is F.linear:
                name=names.get(id(args[1] if len(args)>1 else kw['weight']))
                if name is not None:record(name,result)
            elif func is F.multi_head_attention_forward:
                name=names.get(id(args[11] if len(args)>11 else kw['out_proj_weight']))
                if name is not None:record(name,result[0])
            elif func is F.gelu and candidate:
                if kw.get('approximate','none')!='none':raise ValueError('Exact GELU required')
                row['gelus'].setdefault(observed_phase(),{})[last[0]]=str(result.dtype)
                if result.dtype!=neural_dtype(last[0],expected_dtype,candidate):raise ValueError('Observed GELU precision mismatch')
            return result
    class Kernels(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**({} if kwargs is None else kwargs))
            if candidate and stack and str(func) in ('aten.mm.default','aten.addmm.default'):
                name=stack[-1];wanted=neural_dtype(name,expected_dtype,True)
                actual=[x.dtype for x in args if isinstance(x,torch.Tensor)]
                if not actual or any(d!=wanted for d in actual) or result.dtype!=wanted:
                    raise ValueError('Actual named GEMM operands/output violate stem precision: '+name)
                key=str(func)+':'+','.join(str(d) for d in actual)+'->'+str(result.dtype)
                observed=row['linear_gemms'].setdefault(observed_phase(),{}).setdefault(name,{})
                observed[key]=observed.get(key,0)+1
            for value in ((result,) if isinstance(result,torch.Tensor) else result if isinstance(result,(tuple,list)) else ()):
                if isinstance(value,torch.Tensor):
                    phase=observed_phase();old=row['largest'].get(phase,{})
                    if value.numel()>old.get('elements',0):row['largest'][phase]=dict(elements=value.numel(),shape=list(value.shape),operator=str(func))
            if str(func) in ('aten.mm.default','aten.addmm.default','aten.bmm.default'):
                key=str(func)+':'+','.join(str(x.dtype) for x in args if isinstance(x,torch.Tensor))+'->'+str(result.dtype)
                out=row['kernels'].setdefault(observed_phase(),{});out[key]=out.get(key,0)+1
            return result
    token=PRECISION.set(row)
    try:
        if candidate:
            for name,m in modules.items():
                def before(_m,_a,n=name):stack.append(n)
                def after(_m,_a,_out,n=name):
                    if not stack or stack.pop()!=n:raise ValueError('Named scalar GEMM scope mismatch')
                handles.append(m.register_forward_pre_hook(before))
                handles.append(m.register_forward_hook(after,always_call=True))
        for name,m in modules.items():handles.append(m.register_forward_hook(lambda _m,_a,v,n=name:record(n,v)))
        with Linears(),Kernels():yield row
        if set(row['observed_activations'].get('forward',{}))!=set(modules):raise ValueError('Incomplete observed linear inventory')
        row['sensitive']={phase:{k:sorted(v) for k,v in entries.items()} for phase,entries in row['sensitive'].items()}
        row['shapes']={phase:{k:[list(s) for s in sorted(v)] for k,v in entries.items()} for phase,entries in row['shapes'].items()}
        row['passed']=True
        validate(row,str(expected_dtype),candidate=candidate,inventory=set(modules),backward=bool(row['kernels'].get('backward')))
    finally:
        for h in handles:h.remove()
        PRECISION.reset(token)

def validate(row,expected,*,candidate,inventory=None,backward=False):
    if row.get('training_precision_profile')!=(PROFILE if candidate else None):
        raise ValueError('Missing/changed approved Tigris stem precision profile')
    if (row.get('passed') is not True or row.get('candidate') is not candidate or row.get('expected_activation_dtype')!=expected
            or row.get('parameter_dtypes')!=['torch.float32']):raise ValueError('Invalid observed precision authority')
    acts=row['observed_activations']
    if inventory is not None and set(acts.get('forward',{}))!=set(inventory):raise ValueError('Observed linear inventory changed')
    def wanted(name):return 'torch.float32' if candidate and name in FP32_MAPS else expected
    if not acts.get('forward') or any(v!=wanted(name) for phase in acts.values() for name,v in phase.items()):raise ValueError('Actual scalar activation precision mismatch')
    if candidate:
        named=row.get('linear_gemms',{})
        expected_names={'embed1','embed2','final_score','classifier1','classifier2'}|{f'blocks.{i}.{n}' for i in range(12) for n in ('value','score','fusion','up','gate','down')}
        if set(named.get('forward',{}))!=expected_names:raise ValueError('All 77 actual named scalar GEMMs required')
        if backward and set(named.get('recompute',{}))!={n for n in expected_names if n.startswith('blocks.')}:
            raise ValueError('All 72 checkpointed scalar-map GEMMs required')
        for phase,entries in named.items():
            if phase not in ('forward','recompute') or not set(entries)<=expected_names:raise ValueError('Invalid named GEMM phase/inventory')
            for name,kernels in entries.items():
                if len(kernels)!=1 or any(type(n) is not int or n!=1 for n in kernels.values()):raise ValueError('Exactly one actual GEMM per scalar map required')
                operation=next(iter(kernels));dtype=wanted(name)
                if operation not in {op+':'+','.join([dtype]*count)+'->'+dtype for op,count in (('aten.mm.default',2),('aten.addmm.default',3))}:
                    raise ValueError('Named GEMM raw operand precision differs from declaration')
        forward=row['sensitive'].get('forward',{})
        if not SENSITIVE<=set(forward) or any(forward[k]!=['torch.float32'] for k in SENSITIVE):raise ValueError('Missing actual sensitive FP32 operations')
        if not DOUBLE<=set(forward) or any(forward[k]!=['torch.float64'] for k in DOUBLE):raise ValueError('Missing actual sensitive FP64 operations')
        expected_gelu={'embed1','classifier1'}|{f'blocks.{i}.up' for i in range(12)}
        if set(row['gelus'].get('forward',{}))!=expected_gelu or any(v!=wanted(n) for p in row['gelus'].values() for n,v in p.items()):
            raise ValueError('Incomplete exact-GELU dtype inventory')
        shapes=row['shapes']['forward'];banks=shapes.get('basis',[])
        if not banks or any(len(s)!=4 or s[2:]!=[8,33] for s in banks):raise ValueError('Actual 264-mode basis shape required')
        bound=max(128*384,max(max(b*n*384,b*n*264,b*2*264*32,b*n*n) for b,n,*_ in banks))
        if any(p['elements']>bound for p in row['largest'].values()):raise ValueError('Forbidden broadcast/pair-feature tensor or unaccounted shape')
        if any(len(s)!=5 or s[1:]!=[2,8,33,32] for s in shapes.get('coefficients',[])):raise ValueError('Complete two-measure coefficient bank shape required')
        if not shapes.get('coefficients') or not shapes.get('local_contrast'):raise ValueError('Missing critical intermediate shapes')
    if backward:
        if not row['kernels'].get('backward'):raise ValueError('No actual backward GEMMs observed')
        if candidate:
            recompute=row['sensitive'].get('recompute',{})
            if not row['kernels'].get('recompute') or any(recompute.get(k)!=['torch.float64' if k in DOUBLE else 'torch.float32'] for k in RECOMPUTE):
                raise ValueError('Incomplete checkpoint sensitive recomputation')
        if candidate and expected=='torch.float16':
            for phase in ('forward','backward','recompute'):
                keys=row['kernels'].get(phase,{})
                if not all(type(n) is int and n>0 for n in keys.values()) or not all(any(k.endswith('->'+d) for k in keys) for d in ('torch.float16','torch.float32')):
                    raise ValueError('Actual mixed scalar/field GEMMs required in '+phase)
