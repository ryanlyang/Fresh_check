"""One fixed, user-authorized checkpoint placement; no numerical changes."""
from copy import deepcopy
import hashlib
import json

VERSION='axial_half_query32_rng_preserved_v1'
MASK=(True,False)*4
DESCRIPTOR=dict(version=VERSION,outer_stage_checkpointing=False,
    tile_checkpoint_stages=[0,2,4,6],tile_checkpoint_mask=list(MASK),
    query_chunk=32,preserve_rng_state=True,health='unchanged_legacy',
    precision='unchanged_FP16_learned_FP32_reductions',
    normalization='unchanged_valid_pair_population',
    recompute_profile='actual_checkpointed_particle_tile_backward',
    diagnostic_job='22265945',
    diagnostic_request_sha256='c74b4544b196cd248fce8b17ac27d82479a98d0a6e483a6847ee80e56bc906e6')
POLICY_SHA256=hashlib.sha256(json.dumps(DESCRIPTOR,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def require_policy():
    if (hashlib.sha256(json.dumps(DESCRIPTOR,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=POLICY_SHA256
        or DESCRIPTOR['tile_checkpoint_mask']!=list(MASK)):
        raise ValueError('Fixed half execution policy changed')

def describe(model):
    if not hasattr(model,'stages'):return dict(kind='unchanged_native_control')
    return dict(kind='axial',outer_stage_checkpointing=model.checkpointed,
        tile_checkpoint_mask=[getattr(s,'tile_checkpointed',None) for s in model.stages],
        query_chunk=model.query_chunk)

def require_half(model):
    require_policy()
    from part_ev_axial_memory.model import TilePolicyStage
    from .profiler import ProfiledTile
    if not hasattr(model,'stages'):return
    if (model.checkpointed is not False or model.query_chunk!=32 or len(model.stages)!=8
        or any(type(s) is not TilePolicyStage for s in model.stages)
        or any(type(s.particle) is not ProfiledTile for s in model.stages)
        or tuple(s.tile_checkpointed for s in model.stages)!=MASK):
        raise ValueError('Fixed half checkpoint execution changed')

def half(model):
    from part_ev_axial_memory.model import configure
    from part_ev_measurement_axial.attention import ParticleAttention
    from .profiler import ProfiledTile
    configure(model,'half')
    for stage in model.stages:
        if type(stage.particle) is not ParticleAttention:raise ValueError('Original particle module required')
        stage.particle.__class__=ProfiledTile
    require_half(model);return model

def eager_copy(model):
    require_half(model)
    other=deepcopy(model)
    other.checkpointed=False
    for stage in other.stages:stage.tile_checkpointed=False
    return other
