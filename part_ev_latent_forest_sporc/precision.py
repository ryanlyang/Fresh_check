"""Observed native/learned FP16, scalar FP32, forest FP64 and autograd provenance."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from part_ev_latent_forest.observations import PRECISION,PHASE
from part_ev_latent_forest import shape_audit

SENSITIVE={'norm','bounded_values','bounded_features','scores','correction'}
DOUBLE={'directions','geometry','weights','roots','alpha','matrix','factor','kernel','edge','assignment',
        'messages','joint','joint_features','statistics','pool'}
RECOMPUTE=DOUBLE-{'pool'}
EXCEPTIONS={'mod.latent_forest.'+n for n in ('root_score','alpha_score','output')}

def observed_phase():
    phase=PHASE.get()
    return phase if phase=='recompute' else 'backward' if torch._C._current_autograd_node() is not None else phase

@contextmanager
def backward_phase():
    token=PHASE.set('backward')
    try:yield
    finally:PHASE.reset(token)

@contextmanager
def audit_precision(model,*,expected_dtype,gradient_buckets=()):
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 masters required')
    candidate=hasattr(model.mod,'latent_forest');modules={n:m for n,m in model.named_modules() if isinstance(m,(nn.Linear,nn.Conv1d))}
    names={id(m.weight):n for n,m in modules.items() if isinstance(m,nn.Linear)}
    row=dict(passed=False,candidate=candidate,expected_activation_dtype=str(expected_dtype),parameter_dtypes=['torch.float32'],
        observed_activations={},gelus={},sensitive={},shapes={},kernels={},factor_operations={},largest={},gradient_buckets=list(gradient_buckets),gradient_storage={},
        shape_accounting=shape_audit.POLICY,native_shapes=[],native_largest={},whole_model_largest={},native_pair_views=[])
    native=shape_audit.NativeProvenance(model);handles=[];last=[None]
    def record(name,value):
        row['observed_activations'].setdefault(observed_phase(),{})[name]=str(value.dtype);last[0]=name
        if value.dtype!=(torch.float32 if name in EXCEPTIONS else expected_dtype):raise ValueError('Observed linear dtype: '+name)
    class Linears(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None):
            kw={} if kwargs is None else kwargs;result=func(*args,**kw)
            if func is F.linear:
                name=names.get(id(args[1] if len(args)>1 else kw['weight']))
                if name is not None:record(name,result)
            elif func is F.multi_head_attention_forward:
                name=names.get(id(args[11] if len(args)>11 else kw['out_proj_weight']))
                if name is not None:record(name,result[0])
            elif func is F.gelu and candidate and last[0] and last[0].startswith('mod.latent_forest.'):
                if kw.get('approximate','none')!='none' or result.dtype!=expected_dtype:raise ValueError('Exact eligible GELU dtype required')
                row['gelus'].setdefault(observed_phase(),{})[last[0]]=str(result.dtype)
            return result
    class Kernels(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**({} if kwargs is None else kwargs));phase=observed_phase()
            for value in ((result,) if isinstance(result,torch.Tensor) else result if isinstance(result,(tuple,list)) else ()):
                if not isinstance(value,torch.Tensor):continue
                witness=dict(elements=value.numel(),shape=list(value.shape),operator=str(func),dtype=str(value.dtype))
                if value.numel()>row['whole_model_largest'].get(phase,{}).get('elements',0):row['whole_model_largest'][phase]=witness
                if gradient_storage(value,func,gradient_buckets):
                    key=str(func)+':'+str(value.numel())
                    bank=row['gradient_storage'].setdefault(phase,{})
                    bank[key]=bank.get(key,0)+1
                    continue
                origin=native.classify(phase,operator=func,args=args,result=value)
                target=row['native_largest'] if origin is not None else row['largest']
                if origin is not None:
                    if value.numel()>shape_audit.native_bound(origin['batch'],origin['particles']):raise ValueError('Native layout bound exceeded')
                    witness=dict(witness,**origin)
                if value.numel()>target.get(phase,{}).get('elements',0):target[phase]=witness
            if str(func) in ('aten.mm.default','aten.addmm.default','aten.bmm.default'):
                key=str(func)+':'+','.join(str(x.dtype) for x in args if isinstance(x,torch.Tensor))+'->'+str(result.dtype)
                bank=row['kernels'].setdefault(phase,{});bank[key]=bank.get(key,0)+1
            if 'cholesky' in str(func):
                key=str(func)+':'+','.join(str(x.dtype) for x in args if isinstance(x,torch.Tensor))
                bank=row['factor_operations'].setdefault(phase,{});bank[key]=bank.get(key,0)+1
            return result
    token=PRECISION.set(row)
    try:
        native.install()
        for name,module in modules.items():handles.append(module.register_forward_hook(lambda _m,_a,x,n=name:record(n,x)))
        with Linears(),Kernels():yield row
        row['sensitive']={p:{k:sorted(v) for k,v in fields.items()} for p,fields in row['sensitive'].items()}
        row['shapes']={p:{k:[list(s) for s in sorted(v)] for k,v in fields.items()} for p,fields in row['shapes'].items()}
        row['native_shapes']=[list(s) for s in sorted(native.shapes)];row['native_pair_views']=list(native.pair_views);row['passed']=True
        validate(row,str(expected_dtype),candidate=candidate,inventory=set(modules),backward=bool(row['kernels'].get('backward')))
    finally:
        native.close()
        for handle in handles:handle.remove()
        PRECISION.reset(token)

def validate(row,expected,*,candidate,inventory=None,backward=False):
    if (row.get('passed') is not True or row.get('candidate') is not candidate
            or row.get('expected_activation_dtype')!=expected or row.get('parameter_dtypes')!=['torch.float32']):
        raise ValueError('Invalid observed precision authority')
    buckets=row.get('gradient_buckets',[])
    if (not isinstance(buckets,list) or any(type(n) is not int or n<1 for n in buckets)
            or buckets and (not candidate or sum(buckets)!=2383690)):
        raise ValueError('Invalid actual DDP gradient-bucket inventory')
    for records in row.get('gradient_storage',{}).values():
        for key,count in records.items():
            op,_,size=key.rpartition(':')
            if op not in GRADIENT_STORAGE_OPS or not size.isdigit() or int(size) not in buckets or type(count) is not int or count<1:
                raise ValueError('Unaccounted DDP gradient storage')
    acts=row['observed_activations']
    if inventory is not None and set(acts.get('forward',{}))!=set(inventory):raise ValueError('Missing actual linear execution')
    if not acts.get('forward') or any(v!=('torch.float32' if n in EXCEPTIONS else expected) for p in acts.values() for n,v in p.items()):
        raise ValueError('Actual learned/native dtype mismatch')
    if candidate:
        forward=row['sensitive'].get('forward',{})
        if any(forward.get(k)!=['torch.float32'] for k in SENSITIVE) or any(forward.get(k)!=['torch.float64'] for k in DOUBLE):
            raise ValueError('Missing actual sensitive forest operations')
        gelus={'mod.latent_forest.'+n for n in ('particle_hidden','node_hidden','node_out','context','fusion')}
        if set(row['gelus'].get('forward',{}))!=gelus:raise ValueError('Incomplete exact GELU inventory')
        banks=row['shapes']['forward']['matrix']
        if not banks or any(len(s)!=3 or s[1]!=s[2] or not 1<=s[1]<=128 for s in banks):raise ValueError('One graph per jet required')
        geometries={(b,n) for b,n,_ in banks};shapes=row['shapes']['forward']
        required={k:{(b,n,n) for b,n in geometries} for k in ('weights','matrix','factor','kernel','edge','assignment','joint')}
        required.update(directions={(b,n,16) for b,n in geometries},geometry={(b,n,4) for b,n in geometries},
            roots={(b,n) for b,n in geometries},alpha={(b,) for b,n in geometries},
            messages={(b,n,98) for b,n in geometries},joint_features={(b,16,16) for b,n in geometries},
            statistics={(b,6) for b,n in geometries},pool={(b,64) for b,n in geometries})
        if any(set(map(tuple,shapes.get(k,[])))!=s for k,s in required.items()):raise ValueError('Incomplete forest shape inventory')
        bound=max(512*512,max(max(b*n*n,b*n*128,b*238) for b,n in geometries))
        for phase,witness in row['largest'].items():
            reason=shape_audit.tensor_issue(witness)
            if reason is not None or witness['elements']>bound:
                raise ValueError('Forbidden forest tensor allocation: '+str(dict(witness,phase=phase,bound=bound,reason=reason or 'above_forest_bound')))
        shape_audit.validate(row,geometries)
        phases=('forward','recompute') if backward else ('forward',)
        for phase in phases:
            operations=row['factor_operations'].get(phase,{})
            if not any('linalg_cholesky_ex' in k and 'torch.float64' in k for k in operations):raise ValueError('Missing actual FP64 Cholesky')
            if not any('cholesky_solve' in k and 'torch.float64' in k for k in operations):raise ValueError('Missing actual FP64 identity solve')
    if backward:
        if not row['kernels'].get('backward'):raise ValueError('No actual backward GEMMs observed')
        if candidate:
            recompute=row['sensitive'].get('recompute',{})
            if any(recompute.get(k)!=['torch.float64'] for k in RECOMPUTE):raise ValueError('Incomplete pure-core recomputation')
            for phase,dtypes in (('forward',('torch.float16','torch.float32','torch.float64')),('backward',('torch.float16','torch.float32','torch.float64')),('recompute',('torch.float64',))):
                if expected!='torch.float16':dtypes=('torch.float64',) if phase=='recompute' else ('torch.float32','torch.float64')
                keys=row['kernels'].get(phase,{})
                if not all(any(k.endswith('->'+d) and c>0 for k,c in keys.items()) for d in dtypes):raise ValueError('Missing actual '+phase+' dtype GEMMs')


GRADIENT_STORAGE_OPS={'aten.empty.memory_format','aten.empty_like.default','aten.empty_strided.default',
    'aten.new_empty_strided.default','aten.view.default','aten._unsafe_view.default','aten.as_strided.default',
    'aten.copy_.default','aten.detach.default','aten.zeros.default','aten.zero_.default'}

def gradient_storage(value,operator,buckets):
    return (value.dtype==torch.float32 and value.ndim==1 and value.numel() in buckets
            and str(operator) in GRADIENT_STORAGE_OPS)

def bucket_inventory(model,world):
    if world==1:return ()
    if not isinstance(model,torch.nn.parallel.DistributedDataParallel):raise ValueError('Actual DDP bucket metadata required')
    if not hasattr(model.module.mod,'latent_forest'):return ()
    log=model._get_ddp_logging_data()
    return bucket_sizes(log,sum(p.numel() for p in model.module.parameters()))

def bucket_sizes(log,total):
    """Pure metadata checks; these do not supply hardware/gradient proof."""
    raw=log.get('rebuilt_bucket_sizes') or log.get('bucket_sizes')
    if not isinstance(raw,str):raise ValueError('Missing actual DDP bucket sizes')
    sizes=[int(n.strip()) for n in raw.split(',')]
    if total!=2383690 or any(n<=0 or n%4 for n in sizes) or sum(sizes)!=4*total:
        raise ValueError('Actual FP32 DDP bucket coverage differs from full candidate')
    return tuple(n//4 for n in sizes)
