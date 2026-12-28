"""Observe the adopted core scope and retain every outside-core AMP check."""
from contextlib import contextmanager
from collections import Counter
import threading
import torch
from torch import nn
from part_ev_reciprocal_refinement.precision import PHASE,SCOPE,scope,backward_phase,linear_inventory
from part_ev_reciprocal_refinement import precision as original
from part_ev_reciprocal_refinement_v2.precision import EnginePhase
from .policy import VERSION,CORE_PRECISION
from .execution import require_core

LEARNED=('projection','return','direction_analysis','direction_return')
FORWARD_AUDIT='complete_per_model_forward_v1'
MAX_FORWARDS=100  # The existing latency measurement is the largest window.

def _macro_phase(ops,phase):
    for name in LEARNED:
        records={k:v for k,v in ops.items() if k.startswith(phase+':refinement.'+name+':')
            and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.'))}
        count=sum(records.values())
        if (count!=6 or any(k.rsplit(':',1)[-1]!='torch.float32' for k in records)
            or any('torch.float16' in k or 'torch.bfloat16' in k for k in records)):
            raise ValueError('All six FP32 macro contractions required: '+phase+'/'+name+
                '; observed='+str(count)+'; dtypes='+str(sorted({k.rsplit(':',1)[-1] for k in records})))

def _forward(frame,dtype,*,candidate,inventory):
    ops=frame['functional']
    if not isinstance(ops,dict) or any(type(v) is not int or v<1 for v in ops.values()):
        raise ValueError('Positive integer forward operation counts required')
    original.validate(frame,dtype,candidate=False,inventory=inventory,backward=False)
    if candidate:
        _macro_phase(ops,'forward')
        for name in ('statistics','update'):
            records=[k for k in ops if k.startswith('forward:refinement.'+name+':')]
            if not records or any(k.rsplit(':',1)[-1]!='torch.float32' for k in records):
                raise ValueError('FP32 statistics/update missing or changed')

def validate(row,dtype,*,candidate=True,inventory=None,backward=False,forwards=1):
    if row.get('core_precision')!=(CORE_PRECISION if candidate else None) or row.get('policy')!=VERSION:
        raise ValueError('Adopted core precision authority required')
    # The original module, master, backend and ordinary backward rules apply
    # unchanged. Its old AMP-only macro rule is replaced by the adopted FP32
    # scope below, with six contractions per actual forward/recomputation.
    original.validate(row,dtype,candidate=False,inventory=inventory,backward=backward)
    if backward and row.get('backward_boundary_thread') is None:
        raise ValueError('Logit backward boundary unobserved')
    ops=row['functional']
    frames=row.get('forward_evidence');count=row.get('forward_calls')
    if (row.get('forward_audit')!=FORWARD_AUDIT or type(count) is not int or not 1<=count<=MAX_FORWARDS
        or not isinstance(frames,list) or len(frames)!=count):
        raise ValueError('Complete bounded per-forward precision evidence required')
    if backward and count!=1:raise ValueError('Single training forward and unchanged backward audit required')
    if type(forwards) is not int or not 1<=forwards<=MAX_FORWARDS or count!=forwards:
        raise ValueError('Complete measured forward precision coverage required')
    total=Counter()
    for index,frame in enumerate(frames,1):
        if (not isinstance(frame,dict) or set(frame)!={'index','functional','observed_activations'}
            or type(frame.get('index')) is not int or frame['index']!=index):
            raise ValueError('Ordered exact forward precision evidence required')
        _forward(dict(row,**frame),dtype,candidate=candidate,inventory=inventory)
        total.update({k:v for k,v in frame['functional'].items() if k.startswith('forward:refinement.')})
    observed={k:v for k,v in ops.items() if k.startswith('forward:refinement.')}
    if dict(total)!=observed:raise ValueError('Forward precision ledger differs from observed operations')
    if candidate and backward:_macro_phase(ops,'backward')

@contextmanager
def audit_precision(model,*,expected_dtype=torch.float32):
    from copy import deepcopy
    require_core(model)
    candidate=getattr(model,'refinement_arm','control')!='control'
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 masters required')
    row=dict(policy=VERSION,core_precision=deepcopy(CORE_PRECISION) if candidate else None,
        parameter_dtypes=['torch.float32'],expected_activation_dtype=str(expected_dtype),
        observed_activations={},functional={},phase_context_mismatches={},backward_boundary_thread=None,
        fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,passed=False,
        forward_audit=FORWARD_AUDIT,forward_calls=0,forward_evidence=[])
    phase={'name':'forward'};handles=[];current=None;inventory=linear_inventory(model)
    def begin(_module,_inputs):
        nonlocal current
        if current is not None:raise ValueError('Nested model forward in precision audit')
        if row['forward_calls']>=MAX_FORWARDS:raise ValueError('Forward precision evidence exceeds bounded window')
        phase['name']='forward'
        current=dict(before=dict(row['functional']),observed_activations={})
    def hook(name):
        def observe(_module,_inputs,output):
            row['observed_activations'][name]=str(output.dtype)
            if current is not None:current['observed_activations'][name]=str(output.dtype)
            if output.dtype!=expected_dtype:raise ValueError('Outside-core AMP changed: '+name)
        return observe
    def boundary(_module,_inputs,output):
        nonlocal current
        if current is None:raise ValueError('Unobserved model forward entry')
        delta={k:v-current['before'].get(k,0) for k,v in row['functional'].items()
            if v!=current['before'].get(k,0)}
        frame=dict(index=row['forward_calls']+1,functional=delta,observed_activations=current['observed_activations'])
        try:_forward(dict(row,**frame),str(expected_dtype),candidate=candidate,inventory=inventory)
        except Exception:
            row['failed_forward']=frame;raise
        row['forward_evidence'].append(frame);row['forward_calls']+=1;current=None
        if output.requires_grad:
            def backward(_gradient):
                phase['name']='backward';row['backward_boundary_thread']=threading.get_ident()
            handles.append(output.register_hook(backward))
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):handles.append(module.register_forward_hook(hook(name)))
        handles.append(model.register_forward_pre_hook(begin))
        handles.append(model.register_forward_hook(boundary))
        with original.Operations(row),EnginePhase(row,phase):yield row
        if current is not None:raise ValueError('Incomplete model forward in precision audit')
        macros=getattr(getattr(model,'mod',None),'macros',())
        recomputed=bool(candidate and model.training and macros and all(m.checkpointed for m in macros)
            and row['backward_boundary_thread'] is not None)
        validate(row,str(expected_dtype),candidate=candidate,inventory=inventory,backward=recomputed,forwards=row['forward_calls'])
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not row['fp16_reduced_precision_reduction']:
            raise ValueError('Backend reduction policy changed')
        row['passed']=True
    except Exception as error:
        error.precision_evidence=row;raise
    finally:
        for handle in handles:handle.remove()

inventory=linear_inventory
