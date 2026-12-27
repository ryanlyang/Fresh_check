"""Complete native-plus-half source closure; no data/checkpoint copies."""
from part_ev_measurement_axial_half_sporc.binding import bind
bind(__name__,'protocol',globals())
SOURCE_PACKAGES=tuple(sorted(set(SOURCE_PACKAGES)|{
    'part_ev_measurement_axial_half_source','part_ev_measurement_axial_half_sporc'}))
SOURCE_FILES=tuple(sorted(set(SOURCE_FILES)|{
    'part_ev_measurement_axial_half_source/README.md',
    'part_ev_axial_memory/__init__.py','part_ev_axial_memory/model.py',
    'part_ev_axial_memory/policy.py','part_ev_axial_memory/README.md'}))
