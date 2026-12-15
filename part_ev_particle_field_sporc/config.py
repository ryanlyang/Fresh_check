"""Same architecture/optimization exposure; separately declared distributed execution."""
from copy import deepcopy
from part_ev_particle_field.config import SCIENCE as MODEL_SCIENCE, COUNTS, PARITY, MINUTES
from part_ev_particle_field.config import POLICY as BASE_POLICY, recipe as source_recipe, production_bytes
from part_ev_fullscale.protocol import digest
from part_ev_particle_field.amp_policy import PROFILE as AMP_GRADIENT_POLICY
from part_ev_particle_field.forward_policy import PROFILE as AMP_FORWARD_POLICY

DEFAULT_ALLOCATION_HOURS=120  # Preserve this port's policy independently of new Tigris defaults.

SCHEMA='part_ev_particle_field_sporc_v3'
TASK=dict(architecture='candidate',run_id='PARTICLE_FIELD_OPERATOR_SPORC_RANGER',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='x86_64',partition='tier3',gpu='a100',gpus=2,local_batch=256,
    workers=1,threads=2,cpus=8,memory_gib=128,batchnorm='candidate_RMS_reference_SyncBatchNorm',
    python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python')
DDP_GRADIENT_CASES=(('zero_angles',3),('zero_angles',7),('distinct_angles',3),('distinct_angles',7))
POLICY=dict(BASE_POLICY,world_size=2,local_batch=256,benchmark_bytes=4*2**30,
    ddp_find_unused_parameters=False,gradient_as_bucket_view=True,
    gradient_storage_policy='actual_DDP_logging_flat_FP32_closed_ops_v1',
    ddp_gradient_fixtures=[dict(geometry=g,particles=n) for g,n in DDP_GRADIENT_CASES])
SCIENCE=dict(architecture=deepcopy(MODEL_SCIENCE),execution='two_same_node_A100_DDP_v1',
    global_batch=512,local_batch=256,rank_streams='native_disjoint_file_shards_one_worker_per_rank',
    trimming='native_independent_rank_populations',validation='root_only_continuous_global512',
    cross_platform_checkpoint_transfer=False,cross_platform_score_selection=False)

def recipe():
    value=source_recipe()
    value.update(workers_per_rank=1,ddp_batchnorm=PLATFORM['batchnorm'],
        ddp_trimming='independent_native_rank_trimming',
        ddp_schedule_adaptation='two_same_node_A100_global512_local256',
        validation_stream='root_only_continuous_global512',
        startup_rng='101_plus_rank_after_loaders_restore_exact_after_raw_replay')
    return value

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,amp_forward_policy=AMP_FORWARD_POLICY))
def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']+16*2**20
