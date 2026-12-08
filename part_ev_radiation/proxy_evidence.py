"""Torch-free validation of coherent causal-proxy arithmetic evidence."""
import math

SCHEMA='radiation_coherent_proxy_v1'
LAYOUTS=('contiguous','channel_major','strided')
KINDS=('lightlike','lifted','timelike','masked_zero_pt')
SHAPES=((1,1),(1,17),(1,128),(256,128))
CASES={(batch,n,layout,kind,composite) for batch,n in SHAPES for layout in LAYOUTS
       for kind in KINDS for composite in (False,True)}


def validate(row):
    cases=row.get('cases',[])
    if (row.get('schema')!=SCHEMA or row.get('passed') is not True or len(cases)!=len(CASES)
        or {(r['batch'],r['n'],r['layout'],r['kind'],r['composite']) for r in cases}!=CASES
        or any(r.get('finite_gradient') is not True or r.get('nonnegative_mass') is not True for r in cases)
        or row.get('invalid_inputs_rejected') is not True or row.get('independent_value_gradient') is not True
        or row.get('mass_roundoff_units',float('inf'))<0
        or not math.isfinite(row.get('mass_roundoff_units',float('inf')))
        or row['mass_roundoff_units']>64
        or not 0<=row.get('gradient_tolerance_ratio',float('inf'))<=1):
        raise ValueError('Incomplete/invalid coherent radiation proxy proof')

