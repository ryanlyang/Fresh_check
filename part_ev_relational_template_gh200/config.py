"""Same architecture/optimization exposure; separately declared distributed execution."""
from copy import deepcopy
from part_ev_relational_template.config import SCIENCE as MODEL_SCIENCE, COUNTS, PARITY, MINUTES as BASE_MINUTES
from part_ev_relational_template.config import POLICY as BASE_POLICY, recipe as source_recipe, production_bytes
from part_ev_fullscale.protocol import digest
from part_ev_relational_template.config import IDENTITY_POLICY
from .execution import POLICY as EXECUTION_POLICY
from .restart_policy import PROFILE as RESTART_PROBE_POLICY
DEFAULT_ALLOCATION_HOURS=480
MINUTES=dict(BASE_MINUTES,prepare=60,benchmark=150)

SCHEMA='part_ev_relational_template_gh200_v2'
TASK=dict(architecture='candidate',run_id='RELATIONAL_GRAPH_TEMPLATE_COMPILED_2GH200_RANGER',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=2,nodes=2,gpus_per_node=1,local_batch=256,
    workers=1,threads=4,cpus=12,memory_gib=128,batchnorm='SyncBatchNorm_both_native_backbones',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(BASE_POLICY,world_size=2,local_batch=256,benchmark_bytes=4*2**30,max_seconds=8100,
    ddp_find_unused_parameters=False,gradient_as_bucket_view=True,
    gradient_storage_policy='actual_DDP_logging_flat_FP32_closed_ops_v1',execution=EXECUTION_POLICY,
    production_walltime_minutes=28800,single_training_allocation=True,restart_probe=RESTART_PROBE_POLICY)
SCIENCE=dict(architecture=deepcopy(MODEL_SCIENCE),execution='two_node_GH200_compiled_solver_DDP_v1',
    global_batch=512,local_batch=256,rank_streams='native_disjoint_file_shards_one_worker_per_rank',
    trimming='native_independent_rank_populations',validation='root_only_continuous_global512',
    cuda_rng_visibility='one_visible_generator_per_rank_two_private_rank_states',
    cross_platform_checkpoint_transfer=False,cross_platform_score_selection=False)

def recipe():
    value=source_recipe()
    value.update(workers_per_rank=1,ddp_batchnorm=PLATFORM['batchnorm'],
        ddp_trimming='independent_native_rank_trimming',
        ddp_schedule_adaptation='two_node_GH200_global512_local256',
        validation_stream='root_only_continuous_global512',
        startup_rng='101_plus_rank_after_loaders_restore_exact_after_raw_replay')
    return value

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),parity=PARITY,policy=POLICY,identity_policy=IDENTITY_POLICY))
def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']+16*2**20
