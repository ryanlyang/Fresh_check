"""Fixed memory/recomputation controls, never production authority."""
import hashlib
import json

SCHEMA='axial_memory_recomputation_diagnostic_v2'
OOM_EVIDENCE_POLICY='typed_local_cuda_oom_before_collective_conversion_v1'
MODES={'tile_all':(True,)*8,'half':(True,False)*4,
       'last_two':(False,)*6+(True,)*2,'eager':(False,)*8}
REFERENCE='nested'
RESOURCES=dict(gpus=2,cpus=8,memory_gib=128,threads=2,minutes=120,partition='tier3')
POLICY=dict(schema=SCHEMA,oom_evidence_policy=OOM_EVIDENCE_POLICY,authorizes_training=False,full_trainings=0,resources=RESOURCES,
    modes={k:list(v) for k,v in MODES.items()},health='legacy',outer_checkpoints=False,
    query_chunk=32,global_batch=512,local_batch=256,shapes=[128,64],
    warmup=10,steps=40,windows=[20,20],repeated_order='forward_then_reverse',
    capacity_fraction=.9,shutdown_seconds=900,child_seconds=900,
    selection='minimum_worst_N128_unprofiled_window_after_memory_and_skip_gates_fixed_order_ties',
    qualification='only_selected_execution_all_original_four_cases_both_precisions_both_ranks',
    qualification_failure='no_automatic_fallback_or_production_adoption',
    parity_cases=[[3,618],[7,1770],[65,4291],[128,4291]],
    learning_successes=16,continuation_successes=12,continuation_split_successes=3,
    maximum_probe_attempts=64,overflow='scaled_gradient_before_unscale_first_tail_attempt_rank0',
    raw_limit=2**30,source_limit=32*2**20,metadata_limit=32*2**20,
    log_limit=16*2**20,reserve_bytes=2*2**30,profile_traces=False,
    normalized_pair_cache=False,optimizer_changes=False,production_admission=False)

def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
POLICY_SHA256=digest(POLICY)

def require_policy():
    if (digest(POLICY)!=POLICY_SHA256 or POLICY['modes']!={k:list(v) for k,v in MODES.items()}
        or POLICY['resources']!=RESOURCES or any(len(v)!=8 or any(type(x) is not bool for x in v) for v in MODES.values())):
        raise ValueError('Fixed memory-diagnostic policy changed')

def phase_id(phase,mode=None,repeat=None):
    if phase=='timing' and mode in MODES and type(repeat) is int and repeat in (0,1):return f'timing_{repeat}_{mode}'
    if phase in ('math','qualification','continuation') and mode in MODES and repeat is None:return phase+'_'+mode
    raise ValueError('Undeclared child phase')

def schedule():return [(r,m) for r,order in enumerate((tuple(MODES),tuple(reversed(MODES)))) for m in order]
