"""Untouched eta=.0625 initializer and all parameter objects; new core scope."""
from part_ev_reciprocal_refinement_v2 import model as original
from part_ev_reciprocal_refinement.model import validate_inputs
from .execution import adopt
from .config import SCIENCE,COUNTS
from .policy import CORE_QUALIFICATION_POLICY
def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
    if architecture not in ('candidate','control'):raise ValueError('Fresh candidate/native control only')
    model=original.build_model(architecture,seed=seed,trim=trim,checkpointed=checkpointed)
    return adopt(model) if architecture=='candidate' else model
inventory=original.inventory
nonzero_clone=original.nonzero_clone
def deployment(arm='candidate'):
    return dict(architecture=arm,parameters=COUNTS[arm],science=SCIENCE,
        qualification_policy=CORE_QUALIFICATION_POLICY['version'])
