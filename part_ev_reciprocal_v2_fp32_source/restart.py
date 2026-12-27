"""Original complete state codec plus explicit core precision and live-type guard."""
from copy import deepcopy as _copy
from part_ev_reciprocal_v2_fp32_sporc.binding import bind
bind(__name__,'restart',globals())
from .execution import require_core
from .policy import CORE_PRECISION
_modes=modes
_restore_modes=restore_rng_modes
_validate=validate_payload
def declared(model):
    require_core(model,checkpointed=True)
    return CORE_PRECISION if getattr(model,'refinement_arm','control')!='control' else None
def modes(model):
    value=declared(model);row=_modes(model);row['core_precision']=_copy(value);return row
def legacy(row,model):
    value=declared(model)
    if 'core_precision' not in row.get('modes',{}) or row['modes']['core_precision']!=value:
        raise ValueError('Saved adopted FP32 core precision changed')
    return dict(row,modes={k:v for k,v in row['modes'].items() if k!='core_precision'})
def restore_rng_modes(model,row):return _restore_modes(model,legacy(row,model))
def validate_payload(row,model,authority,**kwargs):return _validate(legacy(row,model),model,authority,**kwargs)
