"""Original v2 recipe/capacity; separately versioned adopted core precision."""
from copy import deepcopy
from part_ev_reciprocal_refinement_v2_source import config as original
from .policy import VERSION,DESCRIPTOR,CORE_PRECISION,CORE_QUALIFICATION_POLICY
for _name in ('CLASSES','COUNTS','PLATFORM','POLICY','PARITY','MINUTES',
    'DATA_CONFIG_SHA256','DATA_CONFIG_LF_SHA256','PROFILE_SCOPES','RESTART_PROBE_POLICY'):
    globals()[_name]=deepcopy(getattr(original,_name))
SCHEMA='part_ev_reciprocal_v2_fp32_source_v1'
SCIENCE=dict(deepcopy(original.SCIENCE),precision=VERSION,core_precision=deepcopy(CORE_PRECISION))
TASK=dict(original.TASK,run_id='RECIPROCAL_V2_FP32_CORE_RANGER')
AMP_GRADIENT_POLICY=dict(deepcopy(original.AMP_GRADIENT_POLICY),
    version='reciprocal_eta00625_fixed256_fp32_core_v1',
    core_qualification_policy=deepcopy(CORE_QUALIFICATION_POLICY))
recipe=original.recipe
production_bytes=original.production_bytes
def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
def science_hash():
    from part_ev_fullscale.protocol import digest
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
        parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,restart_probe_policy=RESTART_PROBE_POLICY))
