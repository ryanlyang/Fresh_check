"""Native independent reconstruction with mandatory v2 scaled and core evidence."""
from part_ev_reciprocal_refinement_v2_sporc.binding import bind
bind(__name__,'evidence',globals())
from part_ev_reciprocal_refinement_v2.policy import FP16_PROBE_LOSS_SCALE,CORE_QUALIFICATION_POLICY
from part_ev_reciprocal_refinement_v2.verification import validate_unscale
from . import force_bank

_native_validate_active=validate_active


def validate_active(row,spec,root,*,actual=True,_cpu_emulation=False,
        geometry_policy=None,geometry_binding=None,geometry_execution='cuda'):
    require(not _cpu_emulation or not actual and row.get('execution')=='cpu','CPU emulation is never actual GPU admission')
    require(row.get('fp16_probe_loss_scale')==FP16_PROBE_LOSS_SCALE
        and row.get('core_qualification_policy')==CORE_QUALIFICATION_POLICY,'Approved v2 qualification policies required')
    if row['amp']:
        require(row.get('force_bank',{}).get('device')==('cpu' if _cpu_emulation else 'cuda'),'Actual CUDA adopted core evidence required')
        require(len(row['cases'])==3,'Every scaled gradient case required')
        for ref in row['cases']:
            raw=Q.load(root,ref)
            validate_unscale(dict(gradients=raw['gradients']['fp16'],
                input_gradient=raw['input_gradients']['fp16'],fp16_probe=raw['fp16_probe']))
    token=force_bank.REQUIRE_CUDA.set(not _cpu_emulation)
    try:return _native_validate_active(row,spec,root,actual=actual,geometry_policy=geometry_policy,
        geometry_binding=geometry_binding,geometry_execution=geometry_execution)
    finally:force_bank.REQUIRE_CUDA.reset(token)
