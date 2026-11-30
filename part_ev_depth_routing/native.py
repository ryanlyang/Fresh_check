"""Candidate-independent baseline factory included in scoped control provenance."""
from part_ev_state_compare.model import build_model as reference_model

def build_native(*,seed=101,trim=True,use_amp=False):
    # Caller owns global initialization seeding. The seed argument also pins
    # the native mechanism-specific initialization; no routing code is imported.
    return reference_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)
