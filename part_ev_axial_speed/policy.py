"""Prospective execution-only experiment, fixed before its GPU measurements."""
import hashlib
import json

SCHEMA='axial_checkpoint_health_diagnostic_v1'
MODES={'nested':(True,True),'stage_only':(True,False),'tile_only':(False,True)}
HEALTH=('legacy','batched')
ARMS=tuple((mode,health) for mode in MODES for health in HEALTH)
RESOURCES=dict(gpus=2,cpus=8,memory_gib=128,threads=2,minutes=120,partition='tier3')
POLICY=dict(schema=SCHEMA,authorizes_training=False,full_trainings=0,
    resources=dict(RESOURCES),
    modes={k:list(v) for k,v in MODES.items()},health=list(HEALTH),query_chunk=32,
    global_batch=512,local_batch=256,shapes=[128,64],warmup=10,steps=40,windows=[20,20],
    repeated_order='forward_then_reverse',profile_steps=1,profile_shapes=[128,64],profile_record_shapes=False,
    profile_arms=[['nested','legacy'],['nested','batched'],['stage_only','batched'],['tile_only','batched']],
    parity_cases=[[3,618],[7,1770],[65,4291],[128,4291]],
    learning_successes=16,continuation_successes=12,continuation_split_successes=3,
    maximum_probe_attempts=64,overflow='scaled_gradient_before_unscale_first_tail_attempt_rank0',
    capacity_fraction=.9,shutdown_seconds=900,raw_limit=4*2**30,
    source_limit=256*2**20,reserve_bytes=4*2**30,
    normalized_pair_cache=False,optimizer_changes=False,production_admission=False)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

POLICY_SHA256=digest(POLICY)

def arm_name(mode,health):
    if mode not in MODES or health not in HEALTH:raise ValueError('Undeclared diagnostic execution')
    return mode+'_'+health

def require_policy():
    if (digest(POLICY)!=POLICY_SHA256 or POLICY['modes']!={k:list(v) for k,v in MODES.items()}
        or POLICY['health']!=list(HEALTH) or POLICY['resources']!=RESOURCES
        or ARMS!=tuple((m,h) for m in MODES for h in HEALTH)):
        raise ValueError('Diagnostic policy changed')
