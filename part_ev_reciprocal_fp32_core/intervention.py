"""Fresh-instance wrapper; original factories, equations and parameter objects stay intact."""
import torch
from types import FunctionType
from part_ev_reciprocal_refinement.refinement import RefinementMacro
from part_ev_reciprocal_refinement_v2 import model as original


class FP32CoreMacro(RefinementMacro):
    def pure(self, x, anchor, bias, valid, details):
        # Native state/anchor and master weights are FP32. Preserve FP64 copies
        # used as independent references; do not cast inputs or detach a graph.
        with torch.autocast(x.device.type, enabled=False):
            return super().pure(x, anchor, bias, valid, details)


def build_model(*args, **kwargs):
    model = original.build_model(*args, **kwargs)
    if getattr(model, 'refinement_arm', None) != 'reciprocal':
        raise ValueError('Only fresh reciprocal-v2 candidate instances are investigated')
    for macro in model.mod.macros:
        if type(macro) is not RefinementMacro or macro.steps != 2:
            raise ValueError('Original two-step macro required')
        macro.__class__ = FP32CoreMacro
    model.fp32_core_diagnostic = True
    return model


def scoped_function(function, **dependencies):
    """Reuse a frozen body with private globals, never monkeypatch a module."""
    copy = FunctionType(function.__code__, dict(function.__globals__, **dependencies),
                        name=function.__name__, argdefs=function.__defaults__, closure=function.__closure__)
    copy.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    return copy


def runtime_step():
    from part_ev_reciprocal_refinement_v2.probe_runtime import step
    from .precision import audit_precision
    return scoped_function(step, audit_precision=audit_precision)


def qualification_role():
    from part_ev_reciprocal_refinement_v2.verification import run_role
    return scoped_function(run_role, build_model=build_model)
