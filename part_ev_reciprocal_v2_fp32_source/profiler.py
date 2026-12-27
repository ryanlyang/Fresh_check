"""Keep the native recomputation label on autograd's worker thread."""
import torch
from part_ev_reciprocal_fp32_core.intervention import FP32CoreMacro
from part_ev_reciprocal_refinement.precision import PHASE


class ProfiledFP32CoreMacro(FP32CoreMacro):
    def pure(self,*args,**kwargs):
        # A CUDA autograd worker need not inherit the caller's ContextVars.
        # Set the phase across Python entry into the native pure function;
        # dispatch-only phase observation cannot open its record_function.
        phase='backward' if torch._C._current_autograd_node() is not None else PHASE.get()
        token=PHASE.set(phase)
        try:return super().pure(*args,**kwargs)
        finally:PHASE.reset(token)
