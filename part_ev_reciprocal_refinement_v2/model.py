"""Same v1 network, three approved scalar initializations before optimizer creation."""
import math
import torch
from part_ev_reciprocal_refinement import model as base
from .config import SCIENCE,COUNTS
from .policy import VERSION,ETA_INIT

def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
    # Original constructor, parameter objects, P/T draws, buffers and global RNG
    # behavior are retained. This module never mutates the v1 factory or config.
    torch.set_num_threads(2)
    model=base.build_model(architecture,seed=seed,trim=trim,checkpointed=checkpointed)
    if architecture!='control':
        if len(model.mod.macros)!=3:raise ValueError('Three independent v2 macros required')
        with torch.no_grad():
            for macro in model.mod.macros:
                macro.t_raw.fill_(math.log(ETA_INIT/(.5-ETA_INIT)))
        model.refinement_variant=VERSION
    else:model.refinement_variant='unchanged_native_control'
    model.validate_buffers()
    return model

inventory=base.inventory
nonzero_clone=base.nonzero_clone

def deployment(arm='candidate'):
    return dict(architecture=arm,parameters=COUNTS[arm],science=SCIENCE,
        readiness='diagnostic_only_not_production_admitted')
