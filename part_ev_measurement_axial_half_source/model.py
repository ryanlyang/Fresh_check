"""Original initialization/parameters; reviewed checkpoint placement on fresh candidates."""
from part_ev_measurement_axial import model as original
from . import execution as X
from .config import SCIENCE,COUNTS

def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True,query_chunk=32):
    if architecture not in ('candidate','control') or query_chunk!=32:
        raise ValueError('Frozen candidate/native-control query32 benchmark only')
    model=original.build_model(architecture,seed=seed,trim=trim,
        checkpointed=checkpointed,query_chunk=query_chunk)
    if architecture=='candidate' and checkpointed:X.half(model)
    return model

inventory=original.inventory

def deployment(arm='candidate'):
    return dict(architecture=arm,parameters=COUNTS[arm],
        science=SCIENCE if arm=='candidate' else 'full_all_eight_state_layerwise')
