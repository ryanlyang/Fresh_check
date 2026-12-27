"""Observe the adopted core scope and retain every outside-core AMP check."""
from contextlib import contextmanager
import threading
import torch
from torch import nn
from part_ev_reciprocal_refinement.precision import PHASE,SCOPE,scope,backward_phase,linear_inventory
from part_ev_reciprocal_refinement import precision as original
from part_ev_reciprocal_refinement_v2.precision import EnginePhase
from .policy import VERSION,CORE_PRECISION
from .execution import require_core

LEARNED=('projection','return','direction_analysis','direction_return')

def validate(row,dtype,*,candidate=True,inventory=None,backward=False):
    if row.get('core_precision')!=(CORE_PRECISION if candidate else None) or row.get('policy')!=VERSION:
        raise ValueError('Adopted core precision authority required')
    # The original module, master, backend and ordinary backward rules apply
    # unchanged. Its old AMP-only macro rule is replaced by the adopted FP32
    # scope below, with the same six forward/recomputed contractions.
    original.validate(row,dtype,candidate=False,inventory=inventory,backward=backward)
    if backward and row.get('backward_boundary_thread') is None:
        raise ValueError('Logit backward boundary unobserved')
    if not candidate:return
    ops=row['functional']
    for phase in ('forward','backward') if backward else ('forward',):
        for name in LEARNED:
            records={k:v for k,v in ops.items() if k.startswith(phase+':refinement.'+name+':')
                and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.'))}
            if (sum(records.values())!=6 or any(k.rsplit(':',1)[-1]!='torch.float32' for k in records)
                or any('torch.float16' in k or 'torch.bfloat16' in k for k in records)):
                raise ValueError('All six FP32 macro contractions required: '+phase+'/'+name)
    for name in ('statistics','update'):
        records=[k for k in ops if k.startswith('forward:refinement.'+name+':')]
        if not records or any(k.rsplit(':',1)[-1]!='torch.float32' for k in records):
            raise ValueError('FP32 statistics/update missing or changed')

@contextmanager
def audit_precision(model,*,expected_dtype=torch.float32):
    from copy import deepcopy
    require_core(model)
    candidate=getattr(model,'refinement_arm','control')!='control'
    if {p.dtype for p in model.parameters()}!={torch.float32}:raise ValueError('FP32 masters required')
    row=dict(policy=VERSION,core_precision=deepcopy(CORE_PRECISION) if candidate else None,
        parameter_dtypes=['torch.float32'],expected_activation_dtype=str(expected_dtype),
        observed_activations={},functional={},phase_context_mismatches={},backward_boundary_thread=None,
        fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,passed=False)
    phase={'name':'forward'};handles=[]
    def hook(name):
        def observe(_module,_inputs,output):
            row['observed_activations'][name]=str(output.dtype)
            if output.dtype!=expected_dtype:raise ValueError('Outside-core AMP changed: '+name)
        return observe
    def boundary(_module,_inputs,output):
        if output.requires_grad:
            def backward(_gradient):
                phase['name']='backward';row['backward_boundary_thread']=threading.get_ident()
            handles.append(output.register_hook(backward))
    try:
        for name,module in model.named_modules():
            if isinstance(module,(nn.Linear,nn.Conv1d)):handles.append(module.register_forward_hook(hook(name)))
        handles.append(model.register_forward_hook(boundary))
        with original.Operations(row),EnginePhase(row,phase):yield row
        macros=getattr(getattr(model,'mod',None),'macros',())
        recomputed=bool(candidate and model.training and macros and all(m.checkpointed for m in macros)
            and row['backward_boundary_thread'] is not None)
        validate(row,str(expected_dtype),candidate=candidate,inventory=linear_inventory(model),backward=recomputed)
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not row['fp16_reduced_precision_reduction']:
            raise ValueError('Backend reduction policy changed')
        row['passed']=True
    except Exception as error:
        error.precision_evidence=row;raise
    finally:
        for handle in handles:handle.remove()

inventory=linear_inventory
