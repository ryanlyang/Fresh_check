"""Original independent evidence checks plus exact half/eager role identity."""
from part_ev_measurement_axial_half_sporc.binding import bind
bind(__name__,'evidence',globals())
from .execution import DESCRIPTOR,require_half
_original_validate_execution=validate_execution

def validate_execution(row,spec,root,*,actual=True):
    from .model import build_model
    require_half(build_model(trim=False))
    raw=Q.load(root,row['packet'])['execution']
    require(row.get('checkpoint_execution')==DESCRIPTOR and raw.get('checkpoint_execution')==DESCRIPTOR,
        'Bound half execution descriptor required')
    expected=[dict(kind='axial',outer_stage_checkpointing=False,
        tile_checkpoint_mask=mask,query_chunk=32) for mask in (DESCRIPTOR['tile_checkpoint_mask'],[False]*8)]
    require(raw.get('role_execution')==expected,
        'Half candidate and genuinely eager checkpoint-reference roles required')
    return _original_validate_execution(row,spec,root,actual=actual)
