"""Label actual tile recomputation, retaining the complete profiling gate."""
import torch
from part_ev_measurement_axial.attention import ParticleAttention
from part_ev_measurement_axial.precision import observed_phase

class ProfiledTile(ParticleAttention):
    def tile(self,*args,**kwargs):
        if observed_phase()=='backward':
            with torch.profiler.record_function('axial.recompute'):
                return super().tile(*args,**kwargs)
        return super().tile(*args,**kwargs)
