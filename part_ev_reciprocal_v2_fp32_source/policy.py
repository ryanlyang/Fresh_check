"""User-adopted precision exception and unchanged scientific envelopes."""
from copy import deepcopy
import hashlib
import json
from part_ev_reciprocal_fp32_core import policy as diagnostic
VERSION='reciprocal_v2_fp32_macros_amp_elsewhere_v1'
DESCRIPTOR=dict(version=VERSION,macro_indices=[0,1,2],steps_per_macro=2,
    scope='entire_original_pure_forward_and_checkpoint_recomputation_autocast_disabled',
    learned_core_contractions='FP32',outside_core='unchanged_native_FP16_AMP',
    fp64_references='preserved_FP64',master_parameters='unchanged_FP32',
    checkpoints='unchanged_three_pure_two_step_macros',eta_init=.0625,
    diagnostic_job='22266276',
    diagnostic_request_sha256='f90c3b63d72e8c73243186c23edc779695a73837ba8171ffb9a7aa51803c7a1e')
def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
POLICY_SHA256=digest(DESCRIPTOR)
CORE_PRECISION=dict(version=VERSION,policy_sha256=POLICY_SHA256,descriptor=deepcopy(DESCRIPTOR))
CORE_QUALIFICATION_POLICY=dict(version='reciprocal_v2_fp32_core_both_fixed_scales_v1',
    precision=deepcopy(CORE_PRECISION),cases=[list(c) for c in diagnostic.CASES],
    powers=list(diagnostic.POWERS),leaves=list(diagnostic.LEAVES),
    outer_gradient_bounds=deepcopy(diagnostic.BOUNDS),force_bounds=deepcopy(diagnostic.FORCE_BOUNDS),
    scalar_references=['independent_CPU_FP32','independent_CPU_FP64'],
    objective_coefficients='unchanged_CPU_FP32_materialized_then_copied',
    scale_invariance='original_units_and_bitwise_forward',bounds_changed=False)
QUALIFICATION_SHA256=digest(CORE_QUALIFICATION_POLICY)
def require_policy():
    if digest(DESCRIPTOR)!=POLICY_SHA256 or CORE_PRECISION!=dict(version=VERSION,
        policy_sha256=POLICY_SHA256,descriptor=DESCRIPTOR) or (
        digest(CORE_QUALIFICATION_POLICY)!=QUALIFICATION_SHA256
        or diagnostic.BOUNDS!=CORE_QUALIFICATION_POLICY['outer_gradient_bounds']
        or diagnostic.FORCE_BOUNDS!=CORE_QUALIFICATION_POLICY['force_bounds']
        or list(diagnostic.POWERS)!=CORE_QUALIFICATION_POLICY['powers']
        or [list(c) for c in diagnostic.CASES]!=CORE_QUALIFICATION_POLICY['cases']):
        raise ValueError('Fixed adopted FP32 core policy changed')
