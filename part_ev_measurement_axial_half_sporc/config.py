"""Independent two-A100 half execution; all original admission limits retained."""
from copy import deepcopy
from part_ev_transformer_sporc.configuration import configure
from part_ev_measurement_axial_half_source import config as source
configure('measurement_axial',globals())
SOURCE_PACKAGE='part_ev_measurement_axial_half_source'
PACKAGE=__package__
SCHEMA=PACKAGE+'_v1'
TITLE='Particle-measurement axial transformer, half tile checkpointing'
JOB_STEM='evaxialhalf_sporc'
SCIENCE=dict(SCIENCE,architecture=deepcopy(source.SCIENCE))
TASK=dict(source.TASK,run_id=source.TASK['run_id']+'_SPORC')

def science_hash():
    from part_ev_fullscale.protocol import digest
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
        parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,
        restart_probe_policy=RESTART_PROBE_POLICY))
