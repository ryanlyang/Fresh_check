"""Independent Tigris authority; original/SPORC default config is untouched."""
from copy import deepcopy
from part_ev_fullscale.protocol import digest
from part_ev_particle_field import config as original
from .precision_policy import PROFILE as TRAINING_PRECISION_PROFILE
from .amp_policy import PROFILE as AMP_GRADIENT_POLICY
from .forward_policy import PROFILE as AMP_FORWARD_POLICY

SCHEMA='part_ev_particle_field_stem_classifier_v1'
SCIENCE=deepcopy(original.SCIENCE)
COUNTS=deepcopy(original.COUNTS);TENSORS=original.TENSORS;CLASSES=deepcopy(original.CLASSES)
PLATFORM=deepcopy(original.PLATFORM);POLICY=deepcopy(original.POLICY);PARITY=deepcopy(original.PARITY)
MINUTES=deepcopy(original.MINUTES);DEFAULT_ALLOCATION_HOURS=original.DEFAULT_ALLOCATION_HOURS
PROFILE_SCOPES=original.PROFILE_SCOPES.copy()
SCIENCE.update(precision='stem_classifier_fp32_other_scalar_fp16_field_fp32_geometry_amplitude_fp64_v1',
    precision_exception=TRAINING_PRECISION_PROFILE['version'])
TASK=dict(architecture='candidate',run_id='PARTICLE_FIELD_STEM_CLASSIFIER_FP32_RANGER',seed=101,recipe='ranger_full_v1')

def recipe():return original.recipe()
def production_bytes(parameters=COUNTS['candidate']):return original.production_bytes(parameters)
def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,tensors=TENSORS,task=TASK,recipe=recipe(),
        policy=POLICY,parity=PARITY,amp_gradient_policy=AMP_GRADIENT_POLICY,
        amp_forward_policy=AMP_FORWARD_POLICY,training_precision_profile=TRAINING_PRECISION_PROFILE))
