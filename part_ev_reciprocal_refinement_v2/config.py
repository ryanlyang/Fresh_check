"""Versioned initialization, inherited equations/recipe and unchanged bounds."""
from copy import deepcopy
from part_ev_fullscale.protocol import digest
from part_ev_reciprocal_refinement import config as base
from .policy import VERSION,ETA_INIT,FP16_PROBE_LOSS_SCALE,VARIANT,CORE_QUALIFICATION_POLICY

SCIENCE=dict(deepcopy(base.SCIENCE),version=VERSION,eta_init=ETA_INIT,
    initialization=base.SCIENCE['initialization']+'_then_three_t_raw_log1_over7')
COUNTS=deepcopy(base.COUNTS)
PARITY=deepcopy(base.PARITY)
AMP_GRADIENT_POLICY=dict(deepcopy(base.AMP_GRADIENT_POLICY),
    version='reciprocal_eta00625_fixed256_probe_v2',fp16_probe_loss_scale=FP16_PROBE_LOSS_SCALE)
RESTART_PROBE_POLICY=deepcopy(base.RESTART_PROBE_POLICY)
recipe=base.recipe

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,parity=PARITY,recipe=recipe(),
        amp_gradient_policy=AMP_GRADIENT_POLICY,restart_probe_policy=RESTART_PROBE_POLICY,variant=VARIANT,
        core_qualification_policy=CORE_QUALIFICATION_POLICY))
