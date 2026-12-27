"""Complete additive source closure; no old tensor/data banks copied."""
from part_ev_reciprocal_v2_fp32_sporc.binding import bind
bind(__name__,'protocol',globals())
from part_ev_reciprocal_refinement_v2_source import protocol as original
SOURCE_PACKAGES=tuple(sorted(set(original.SOURCE_PACKAGES)|{
    'part_ev_reciprocal_v2_fp32_sporc','part_ev_reciprocal_v2_fp32_source',
    'part_ev_reciprocal_fp32_core','part_ev_reciprocal_core_precision'}))
SOURCE_FILES=tuple(sorted(set(original.SOURCE_FILES)|{
    'part_ev_reciprocal_v2_fp32_source/README.md','part_ev_reciprocal_v2_fp32_source/ADOPTION_20261227.md',
    'part_ev_reciprocal_fp32_core/README.md','part_ev_reciprocal_core_precision/README.md'}))
