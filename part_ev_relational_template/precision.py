"""Observed linear/GELU, sensitive-operation, shape and actual GEMM evidence."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from .observations import PRECISION,PHASE
from . import shape_audit

SENSITIVE={'directions','masses','costs','solver','correction'}
DOUBLE={'relations','powers','moments','quadratic','relation_gradient','summaries','objectives','pool'}
RECOMPUTE={'solver','quadratic','relation_gradient','summaries','objectives','pool','correction'}
EXCEPTIONS={'mod.relational_template.output'}

def observed_phase():
    """CUDA autograd workers need not inherit the caller's Python ContextVars."""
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
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 masters required')
    candidate=hasattr(model.mod,'relational_template');modules={n:m for n,m in model.named_modules() if isinstance(m,(nn.Linear,nn.Conv1d))}
    names={id(m.weight):n for n,m in modules.items() if isinstance(m,nn.Linear)}
    row=dict(passed=False,candidate=candidate,expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},gelus={},sensitive={},shapes={},kernels={},largest={},
        shape_accounting=shape_audit.POLICY,native_shapes=[],native_largest={},whole_model_largest={})
    native=shape_audit.NativeProvenance(model)
    handles=[];last=[None]
    def record(name,value):
        row['observed_activations'].setdefault(observed_phase(),{})[name]=str(value.dtype);last[0]=name
        if value.dtype!=(torch.float32 if name in EXCEPTIONS else expected_dtype):raise ValueError('Observed linear precision mismatch: '+name)
    class Linears(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None):
            kw={} if kwargs is None else kwargs;result=func(*args,**kw)
            if func is F.linear:
                name=names.get(id(args[1] if len(args)>1 else kw['weight']))
                if name is not None:record(name,result)
            elif func is F.multi_head_attention_forward:
                name=names.get(id(args[11] if len(args)>11 else kw['out_proj_weight']))
                if name is not None:record(name,result[0])
            elif func is F.gelu and candidate and last[0] and last[0].startswith('mod.relational_template.'):
                if kw.get('approximate','none')!='none':raise ValueError('Exact GELU required')
                row['gelus'].setdefault(observed_phase(),{})[last[0]]=str(result.dtype)
                if result.dtype!=expected_dtype:raise ValueError('Observed GELU precision mismatch')
            return result
    class Kernels(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**({} if kwargs is None else kwargs))
            for value in ((result,) if isinstance(result,torch.Tensor) else result if isinstance(result,(tuple,list)) else ()):
                if isinstance(value,torch.Tensor):
                    phase=observed_phase()
                    witness=dict(elements=value.numel(),shape=list(value.shape),operator=str(func),dtype=str(value.dtype))
                    old=row['whole_model_largest'].get(phase,{})
                    if value.numel()>old.get('elements',0):row['whole_model_largest'][phase]=witness
                    origin=native.classify(phase)
                    if origin is not None:
                        if value.numel()>shape_audit.native_bound(origin['batch'],origin['particles']):
                            raise ValueError('Native allocation exceeds its existing layout bound: '+str(dict(witness,**origin)))
                        old=row['native_largest'].get(phase,{})
                        if value.numel()>old.get('elements',0):row['native_largest'][phase]=dict(witness,**origin)
                        continue
                    old=row['largest'].get(phase,{})
                    if value.numel()>old.get('elements',0):row['largest'][phase]=witness
            if str(func) in ('aten.mm.default','aten.addmm.default','aten.bmm.default'):
                key=str(func)+':'+','.join(str(x.dtype) for x in args if isinstance(x,torch.Tensor))+'->'+str(result.dtype)
                out=row['kernels'].setdefault(observed_phase(),{});out[key]=out.get(key,0)+1
            return result
    token=PRECISION.set(row)
    try:
        native.install()
        for name,m in modules.items():handles.append(m.register_forward_hook(lambda _m,_a,v,n=name:record(n,v)))
        with Linears(),Kernels():yield row
        if set(row['observed_activations'].get('forward',{}))!=set(modules):raise ValueError('Incomplete observed linear inventory')
        row['sensitive']={phase:{k:sorted(v) for k,v in entries.items()} for phase,entries in row['sensitive'].items()}
        row['shapes']={phase:{k:[list(s) for s in sorted(v)] for k,v in entries.items()} for phase,entries in row['shapes'].items()}
        row['native_shapes']=[list(s) for s in sorted(native.shapes)]
        row['passed']=True
        validate(row,str(expected_dtype),candidate=candidate,inventory=set(modules),backward=bool(row['kernels'].get('backward')))
    finally:
        native.close()
        for h in handles:h.remove()
        PRECISION.reset(token)

def validate(row,expected,*,candidate,inventory=None,backward=False):
    if 'gradient_storage' in row or 'gradient_buckets' in row:
        raise ValueError('Single-GH200 audit has no DDP bucket allowance')
    if (row.get('passed') is not True or row.get('candidate') is not candidate or row.get('expected_activation_dtype')!=expected
            or row.get('parameter_dtypes')!=['torch.float32']):raise ValueError('Invalid observed precision authority')
    acts=row['observed_activations']
    if inventory is not None and set(acts.get('forward',{}))!=set(inventory):raise ValueError('Observed linear inventory changed')
    if not acts.get('forward') or any(v!=('torch.float32' if name in EXCEPTIONS else expected) for phase in acts.values() for name,v in phase.items()):raise ValueError('Actual scalar activation precision mismatch')
    if candidate:
        forward=row['sensitive'].get('forward',{})
        if not SENSITIVE<=set(forward) or any(forward[k]!=['torch.float32'] for k in SENSITIVE):raise ValueError('Missing actual sensitive FP32 operations')
        if not DOUBLE<=set(forward) or any(forward[k]!=['torch.float64'] for k in DOUBLE):raise ValueError('Missing actual sensitive FP64 operations')
        expected_gelu={'mod.relational_template.'+n for n in ('particle_hidden','context','atom_hidden','atom_out','score_hidden')}
        if set(row['gelus'].get('forward',{}))!=expected_gelu or any(v!=expected for p in row['gelus'].values() for v in p.values()):
            raise ValueError('Incomplete new-head exact-GELU dtype inventory')
        banks=row['shapes']['forward'].get('relations',[])
        if not banks or any(len(s)!=4 or s[1]!=2 or s[2]!=s[3] or s[2]>128 for s in banks):
            raise ValueError('Shared two-channel relation bank required')
        expected_plans=sorted({(b,10,n,9) for b,_,n,_ in banks})
        shapes=row['shapes']['forward']
        if any(sorted(map(tuple,shapes.get(k,[])))!=expected_plans for k in ('costs','solver')):
            raise ValueError('All ten class hypotheses and nine destinations must actually execute')
        expected_shapes=dict(directions={(b,n,32) for b,_,n,_ in banks},masses={(b,n) for b,_,n,_ in banks},
            powers={(b,2,5,n) for b,_,n,_ in banks},moments={(10,4,9,9)},
            quadratic={(b,10,4) for b,_,n,_ in banks},relation_gradient=set(expected_plans),
            summaries={(b,10,8,42) for b,_,n,_ in banks},objectives={(b,10,12) for b,_,n,_ in banks},
            pool={(b,10,32) for b,_,n,_ in banks},correction={(b,10) for b,_,n,_ in banks}|{(b,10,64) for b,_,n,_ in banks})
        if any(set(map(tuple,shapes.get(k,[])))!=expected for k,expected in expected_shapes.items()):
            raise ValueError('Incomplete or inconsistent actual relational intermediate shapes')
        bound=max(512*512,max(max(8*b*n*n,b*10*n*9*4,b*n*512) for b,_,n,_ in banks))
        for phase,witness in row['largest'].items():
            issue=shape_audit.tensor_issue(witness)
            if issue is not None:
                raise ValueError('Malformed relational allocation witness: '+str(dict(witness,phase=phase,reason=issue)))
            if witness['elements']>bound:
                raise ValueError('Forbidden replicated pair/atom-pair tensor: '+str(dict(witness,phase=phase,bound=bound)))
        shape_audit.validate(row,{(b,n) for b,_,n,_ in banks})
    if backward:
        if not row['kernels'].get('backward'):raise ValueError('No actual backward GEMMs observed')
        if candidate:
            recompute=row['sensitive'].get('recompute',{})
            if not row['kernels'].get('recompute') or any(recompute.get(k)!=['torch.float64' if k in DOUBLE else 'torch.float32'] for k in RECOMPUTE):
                raise ValueError('Incomplete checkpoint sensitive recomputation')
        if candidate and expected=='torch.float16':
            for phase in ('forward','backward','recompute'):
                keys=row['kernels'].get(phase,{})
                if not all(type(n) is int and n>0 for n in keys.values()) or not all(any(k.endswith('->'+d) for k in keys) for d in ('torch.float16','torch.float32','torch.float64')):
                    raise ValueError('Actual mixed neural/solver/relation GEMMs required in '+phase)
