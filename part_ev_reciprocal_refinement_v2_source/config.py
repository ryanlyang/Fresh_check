"""Approved v2 science with unchanged native numerical/recipe boundaries."""
from part_ev_reciprocal_refinement_v2_sporc.binding import bind
bind(__name__,'config',globals())
from part_ev_reciprocal_refinement_v2 import config as V2
from part_ev_reciprocal_refinement_v2.policy import CORE_QUALIFICATION_POLICY
SCHEMA='part_ev_reciprocal_refinement_v2_source_v1'
SCIENCE=deepcopy(V2.SCIENCE)
TASK=dict(TASK,run_id='RECIPROCAL_REFINEMENT_V2_RANGER')
AMP_GRADIENT_POLICY=dict(deepcopy(V2.AMP_GRADIENT_POLICY),
    core_qualification_policy=deepcopy(CORE_QUALIFICATION_POLICY))
