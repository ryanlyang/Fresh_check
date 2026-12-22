"""Source-view closure and owned proof codecs; production uses the separate port."""
from part_ev_reciprocal_refinement_v2_sporc.binding import bind
bind(__name__,'protocol',globals())
SOURCE_PACKAGES=tuple(sorted(set(SOURCE_PACKAGES)|{
    'part_ev_reciprocal_refinement_v2_source','part_ev_reciprocal_refinement_v2','part_ev_reciprocal_refinement_v2_sporc','part_ev_transformer_sporc'}))
SOURCE_FILES=tuple(sorted(set(SOURCE_FILES)|{
    'part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md',
    'part_ev_reciprocal_refinement_v2/README.md','part_ev_reciprocal_refinement_v2_source/README.md'}))
