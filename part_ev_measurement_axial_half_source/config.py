"""Unchanged axial science/recipe, with a source-bound execution descriptor."""
from copy import deepcopy
from part_ev_measurement_axial import config as original
from .execution import VERSION,DESCRIPTOR
for _name in ('CLASSES','FAMILIES','EDGE_FACTOR','COUNTS','PLATFORM','POLICY','PARITY','MINUTES',
    'DEFAULT_ALLOCATION_HOURS','DATA_CONFIG_SHA256','DATA_CONFIG_LF_SHA256','PROFILE_SCOPES',
    'AMP_GRADIENT_POLICY','RESTART_PROBE_POLICY'):
    globals()[_name]=deepcopy(getattr(original,_name))
SCHEMA='part_ev_measurement_axial_half_source_v1'
SCIENCE=dict(deepcopy(original.SCIENCE),checkpoint=VERSION,checkpoint_execution=deepcopy(DESCRIPTOR))
TASK=dict(original.TASK,run_id='PARTICLE_MEASUREMENT_AXIAL_HALF_RANGER')
recipe=original.recipe
production_bytes=original.production_bytes

def science_hash():
    from part_ev_fullscale.protocol import digest
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
        parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,
        restart_probe_policy=RESTART_PROBE_POLICY))

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
