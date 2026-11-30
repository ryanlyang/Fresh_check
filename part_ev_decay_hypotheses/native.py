"""Candidate-independent control construction; caller owns the native RNG."""
from part_ev_state_compare.model import build_model as reference_model

def build_native(*,seed=101,trim=True,use_amp=False):
    return reference_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)

