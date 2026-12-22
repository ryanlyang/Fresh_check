"""Original contractions/scopes with the corrected observer and full dtype checks."""
from part_ev_reciprocal_refinement.precision import *
from part_ev_reciprocal_refinement import precision as original
from part_ev_reciprocal_refinement_v2.precision import audit_precision

def validate(row,dtype,*,candidate=True,inventory=None,backward=False):
    original.validate(row,dtype,candidate=candidate,inventory=inventory,backward=backward)
    if candidate and backward:
        for scope_name in ('projection','return','direction_analysis','direction_return'):
            records=[k for k in row['functional']
                if k.startswith('backward:refinement.'+scope_name+':')
                and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.'))]
            if any(k.rsplit(':',1)[-1]!=dtype for k in records):
                raise ValueError('Recomputed learned contraction dtype: '+scope_name)
