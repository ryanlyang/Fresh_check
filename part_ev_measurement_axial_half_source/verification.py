"""Full native proof bank, using half execution and a genuinely eager reference."""
from copy import deepcopy as _copy
from types import FunctionType,SimpleNamespace
from part_ev_measurement_axial_half_sporc.binding import bind
bind(__name__,'verification',globals())
from .execution import DESCRIPTOR,eager_copy,describe

_original_execution=execution
_original_extend=Q.extend_numerical_state

def execution(device,*,packet_root=None,shared_ref=None):
    observed=[]
    def reference(model):
        other=eager_copy(model)
        observed.extend((describe(model),describe(other)))
        return other
    def extend(root,ref,payload):
        if len(observed)!=2:raise ValueError('Actual half/eager model roles unobserved')
        return _original_extend(root,ref,dict(payload,
            checkpoint_execution=_copy(DESCRIPTOR),role_execution=_copy(observed)))
    packets=SimpleNamespace(**{k:v for k,v in vars(Q).items() if not k.startswith('__')})
    packets.extend_numerical_state=extend
    run=FunctionType(_original_execution.__code__,dict(_original_execution.__globals__,
        deepcopy=reference,Q=packets),argdefs=_original_execution.__defaults__)
    run.__kwdefaults__=dict(_original_execution.__kwdefaults__ or {})
    row=run(device,packet_root=packet_root,shared_ref=shared_ref)
    row['checkpoint_execution']=_copy(DESCRIPTOR)
    return row
