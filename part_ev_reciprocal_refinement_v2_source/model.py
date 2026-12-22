from part_ev_reciprocal_refinement_v2.model import build_model,inventory,nonzero_clone
from part_ev_reciprocal_refinement.model import validate_inputs
from .config import SCIENCE,COUNTS
from part_ev_reciprocal_refinement_v2.policy import CORE_QUALIFICATION_POLICY

def deployment(arm='candidate'):
    return dict(architecture=arm,parameters=COUNTS[arm],science=SCIENCE,
        qualification_policy=CORE_QUALIFICATION_POLICY['version'])
