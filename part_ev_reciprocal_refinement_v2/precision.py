"""Observe the original precision contract across autograd worker threads.

The original validator still requires every module and all six contractions in
each forward/recomputed scope. Only the phase label uses shared audit state,
set at the logit-gradient boundary, instead of assuming ContextVar propagation.
"""
from contextlib import contextmanager
import threading
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from part_ev_reciprocal_refinement import precision as original


class EnginePhase(TorchDispatchMode):
    def __init__(self, row, phase):
        super().__init__();self.row=row;self.phase=phase

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        actual=self.phase['name'];context=original.PHASE.get()
        if context!=actual:
            key=actual+':context='+str(context)
            mismatches=self.row['phase_context_mismatches']
            mismatches[key]=mismatches.get(key,0)+1
        token=original.PHASE.set(actual)
        try:return func(*args,**(kwargs or {}))
        finally:original.PHASE.reset(token)


def validate(row,dtype,*,candidate=True,inventory=None,backward=False):
    original.validate(row,dtype,candidate=candidate,inventory=inventory,backward=backward)
    if row.get('phase_tracking')!='shared_logit_gradient_boundary_v1':raise ValueError('Explicit audit phase identity required')
    if backward and row.get('backward_boundary_thread') is None:raise ValueError('Logit backward boundary unobserved')
    if backward and candidate:
        for scope in ('projection','return','direction_analysis','direction_return'):
            records=[k for k in row['functional'] if k.startswith('backward:refinement.'+scope+':')
                and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.'))]
            if any(k.rsplit(':',1)[-1]!=dtype for k in records):
                raise ValueError('Recomputed learned contraction dtype: '+scope)


@contextmanager
def audit_precision(model,*,expected_dtype=torch.float32):
    phase={'name':'forward'};handles=[];row=None
    def boundary(_module,_inputs,output):
        if not isinstance(output,torch.Tensor):raise ValueError('One logit tensor required for phase audit')
        if output.requires_grad:
            def backward(_gradient):
                phase['name']='backward'
                row['backward_boundary_thread']=threading.get_ident()
            handles.append(output.register_hook(backward))
    try:
        with original.audit_precision(model,expected_dtype=expected_dtype) as row:
            row.update(phase_tracking='shared_logit_gradient_boundary_v1',phase_context_mismatches={},
                forward_thread=threading.get_ident(),backward_boundary_thread=None)
            handles.append(model.register_forward_hook(boundary))
            # Enter after the original observer: this mode labels its records,
            # including records produced in an autograd/recompute worker.
            with EnginePhase(row,phase):yield row
        candidate=getattr(model,'refinement_arm','control')!='control'
        macros=getattr(getattr(model,'mod',None),'macros',())
        recomputed=bool(candidate and model.training and row['backward_boundary_thread'] is not None
            and macros and all(m.checkpointed for m in macros))
        validate(row,str(expected_dtype),candidate=candidate,inventory=original.linear_inventory(model),backward=recomputed)
    except ValueError as error:
        if row is not None:row['passed']=False;error.precision_evidence=row
        raise
    finally:
        for handle in handles:handle.remove()
