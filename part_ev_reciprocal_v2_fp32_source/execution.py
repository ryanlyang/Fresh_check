"""Adopt the exact reviewed subclass only on fresh candidate instances."""
from copy import deepcopy
from .policy import DESCRIPTOR,VERSION,require_policy
def require_core(model,*,checkpointed=None):
    require_policy()
    if getattr(model,'refinement_arm',None)=='control':return
    from part_ev_reciprocal_fp32_core.intervention import FP32CoreMacro
    macros=model.mod.macros
    if (getattr(model,'refinement_arm',None)!='reciprocal' or len(macros)!=3
        or any(type(m) is not FP32CoreMacro or m.steps!=2 for m in macros)
        or (checkpointed is not None and any(m.checkpointed is not checkpointed for m in macros))
        or getattr(model,'core_precision_policy',None)!=DESCRIPTOR):
        raise ValueError('Adopted FP32 reciprocal execution changed')
def adopt(model):
    from part_ev_reciprocal_refinement.refinement import RefinementMacro
    from part_ev_reciprocal_fp32_core.intervention import FP32CoreMacro
    for macro in model.mod.macros:
        if type(macro) is not RefinementMacro or macro.steps!=2:raise ValueError('Fresh original two-step macros required')
        macro.__class__=FP32CoreMacro
    model.core_precision_policy=deepcopy(DESCRIPTOR)
    require_core(model);return model
def describe(model):
    require_core(model)
    return dict(precision=VERSION,checkpointed=[m.checkpointed for m in model.mod.macros])
