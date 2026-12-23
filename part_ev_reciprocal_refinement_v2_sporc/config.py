"""Independent v2 authority; v1 ports and resource requests remain unchanged."""
from copy import deepcopy
from part_ev_transformer_sporc.configuration import configure
from part_ev_reciprocal_refinement_v2_source import config as source
configure('reciprocal_refinement',globals())
SOURCE_PACKAGE='part_ev_reciprocal_refinement_v2_source'
PACKAGE=__package__
SCHEMA=PACKAGE+'_v1'
TITLE='Reciprocal energy refinement v2 (eta=.0625)'
JOB_STEM='evreciprocalv2_sporc'
SCIENCE=dict(SCIENCE,architecture=deepcopy(source.SCIENCE))
TASK=dict(source.TASK,run_id=source.TASK['run_id']+'_SPORC')
AMP_GRADIENT_POLICY=deepcopy(source.AMP_GRADIENT_POLICY)
from part_ev_native_geometry.policy import VERSION as GEOMETRY_POLICY,POLICY_SHA256 as GEOMETRY_POLICY_SHA256
POLICY=dict(POLICY,geometry_qualification=dict(version=GEOMETRY_POLICY,policy_sha256=GEOMETRY_POLICY_SHA256))
from part_ev_native_mass.policy import VERSION as MASS_POLICY,POLICY_SHA256 as MASS_POLICY_SHA256
POLICY=dict(POLICY,mass_qualification=dict(version=MASS_POLICY,policy_sha256=MASS_POLICY_SHA256))

def science_hash():
    from part_ev_fullscale.protocol import digest
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
        parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,
        restart_probe_policy=RESTART_PROBE_POLICY))
