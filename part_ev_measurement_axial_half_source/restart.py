"""Existing exact/trajectory codec plus checkpoint-placement identity."""
from copy import deepcopy as _copy
from part_ev_measurement_axial_half_sporc.binding import bind
bind(__name__,'restart',globals())
from .execution import DESCRIPTOR,require_half
_original_modes=modes
_original_restore_modes=restore_rng_modes
_original_validate_payload=validate_payload

def modes(model):
    require_half(model)
    row=_original_modes(model)
    row['checkpoint_execution']=_copy(DESCRIPTOR) if hasattr(model,'stages') else None
    return row

def restore_rng_modes(model,row):
    require_half(model)
    expected=DESCRIPTOR if hasattr(model,'stages') else None
    if 'checkpoint_execution' not in row.get('modes',{}) or row['modes']['checkpoint_execution']!=expected:
        raise ValueError('Checkpoint execution descriptor changed')
    legacy=dict(row,modes={k:v for k,v in row['modes'].items() if k!='checkpoint_execution'})
    return _original_restore_modes(model,legacy)

def validate_payload(row,model,authority,**kwargs):
    require_half(model)
    expected=DESCRIPTOR if hasattr(model,'stages') else None
    if 'checkpoint_execution' not in row.get('modes',{}) or row['modes']['checkpoint_execution']!=expected:
        raise ValueError('Checkpoint execution descriptor changed')
    legacy=dict(row,modes={k:v for k,v in row['modes'].items() if k!='checkpoint_execution'})
    return _original_validate_payload(legacy,model,authority,**kwargs)
