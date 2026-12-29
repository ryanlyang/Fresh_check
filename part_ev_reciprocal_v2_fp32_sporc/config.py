"""New precision authority; original v2 bounds/resources/recipe stay fixed."""
from copy import deepcopy
from part_ev_reciprocal_refinement_v2_sporc import config as original
from part_ev_reciprocal_v2_fp32_source import config as source
for _name in ('METHOD','PLAN','COUNTS','PLATFORM','POLICY','PARITY','MINUTES','GRADIENT_TENSORS',
    'BN_MODULES','RESTART_PROBE_POLICY','GEOMETRY_POLICY','MASS_POLICY',
    'DATA_CONFIG_SHA256','DATA_CONFIG_LF_SHA256','PROFILE_SCOPES','DEFAULT_ALLOCATION_HOURS'):
    globals()[_name]=deepcopy(getattr(original,_name))
PACKAGE=__package__
SOURCE_PACKAGE='part_ev_reciprocal_v2_fp32_source'
SCHEMA=PACKAGE+'_v1'
TITLE='Reciprocal v2, adopted FP32 macros with AMP elsewhere'
JOB_STEM='evrecipv2fp32_sporc'
# Run the identical mandatory disposable profile before the lengthy bank.
# This changes check order only; no evidence, timing arm or gate is omitted.
PROFILE_BEFORE_INDEPENDENT=True
INFERENCE_PRECISION_PRECHECK=True
# V3 used 75m44s before candidate validation and the full control arm.
# Keep all work and the original shutdown reserve in a fresh four-hour request.
MINUTES=dict(MINUTES,benchmark=240)
POLICY=dict(POLICY,max_seconds=MINUTES['benchmark']*60-POLICY['shutdown_margin'])
SCIENCE=dict(deepcopy(original.SCIENCE),architecture=deepcopy(source.SCIENCE))
TASK=dict(source.TASK,run_id=source.TASK['run_id']+'_SPORC')
AMP_GRADIENT_POLICY=deepcopy(source.AMP_GRADIENT_POLICY)
POLICY=dict(POLICY,core_precision=deepcopy(source.CORE_PRECISION))
recipe=original.recipe
production_bytes=original.production_bytes

def science_hash():
    from part_ev_fullscale.protocol import digest
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
        parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,
        restart_probe_policy=RESTART_PROBE_POLICY))

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
