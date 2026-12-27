"""Unchanged numerical envelopes, with new precision and core-bank authority."""
from part_ev_reciprocal_v2_fp32_sporc.binding import bind,rebind
bind(__name__,'evidence',globals())
from part_ev_reciprocal_refinement_v2_source import evidence as approved
from part_ev_reciprocal_refinement_v2.policy import FP16_PROBE_LOSS_SCALE
from part_ev_reciprocal_refinement_v2.verification import validate_unscale
from .policy import CORE_QUALIFICATION_POLICY,CORE_PRECISION,VERSION
from . import force_bank
_native_validate_active=validate_active
_execution=validate_execution
_active=rebind(approved.validate_active,globals())

def validate_active(row,spec,root,*,actual=True,_cpu_emulation=False,
        geometry_policy=None,geometry_binding=None,geometry_execution='cuda'):
    with force_bank.binding(geometry_binding):
        return _active(row,spec,root,actual=actual,_cpu_emulation=_cpu_emulation,
            geometry_policy=geometry_policy,geometry_binding=geometry_binding,geometry_execution=geometry_execution)

def validate_execution(row,spec,root,*,actual=True):
    raw=Q.load(root,row['packet'])['execution']
    require(row.get('core_precision')==raw.get('core_precision')==CORE_PRECISION,'Adopted execution authority required')
    require(raw.get('role_execution')==[dict(precision=VERSION,checkpointed=mask)
        for mask in ([True]*3,[False]*3)],'Actual FP32-core checkpoint/eager roles required')
    return _execution(row,spec,root,actual=actual)
