"""Compiled same-node A100 execution; fixed science, bounded multi-allocation cost."""
from copy import deepcopy
from part_ev_relational_template.config import SCIENCE as MODEL_SCIENCE,COUNTS,PARITY,MINUTES as BASE_MINUTES
from part_ev_relational_template.config import POLICY as BASE_POLICY,recipe as source_recipe,production_bytes,IDENTITY_POLICY
from part_ev_fullscale.protocol import digest
from .execution import POLICY as EXECUTION_POLICY
from .restart_policy import PROFILE as RESTART_PROBE_POLICY
from .loader_evidence import POLICY as LOADER_POLICY

SCHEMA='part_ev_relational_compiled_sporc_v1'
TASK=dict(architecture='candidate',run_id='RELATIONAL_GRAPH_TEMPLATE_COMPILED_2A100_RANGER',seed=101,recipe='ranger_full_v1')
DEFAULT_ALLOCATION_HOURS=480
DEFAULT_MAX_TRAIN_HOURS=960
MINUTES=dict(BASE_MINUTES,prepare=60)
PLATFORM=dict(machine='x86_64',partition='tier3',gpu='a100',gpus=2,local_batch=256,
    workers=1,threads=2,cpus=8,memory_gib=128,batchnorm='SyncBatchNorm_both_native_backbones',
    python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python')
POLICY=dict(BASE_POLICY,world_size=2,local_batch=256,benchmark_bytes=4*2**30,
    ddp_find_unused_parameters=False,gradient_as_bucket_view=True,
    gradient_storage_policy='actual_DDP_logging_flat_FP32_closed_ops_v1',execution=EXECUTION_POLICY,
    restart_probe=RESTART_PROBE_POLICY,loader_lifecycle=LOADER_POLICY,max_allocation_hours=480,max_train_hours=960,
    recovery='explicit_terminal_jobs_complete_state_up_to_eight_recoveries',
    cost='authenticated_actual_training_elapsed_plus_new_reserved_requests_never_exceed_total')
SCIENCE=dict(architecture=deepcopy(MODEL_SCIENCE),execution='same_node_two_A100_compiled_solver_DDP_cooperative_loaders_v3',
    global_batch=512,local_batch=256,rank_streams='native_disjoint_file_shards_one_worker_per_rank',
    trimming='native_independent_rank_populations',validation='root_only_continuous_global512',
    cuda_rng_visibility='two_visible_generators_in_each_of_two_private_rank_states',
    cross_platform_checkpoint_transfer=False,cross_platform_score_selection=False)


def recipe():
    value=source_recipe()
    value.update(workers_per_rank=1,ddp_batchnorm=PLATFORM['batchnorm'],
        ddp_trimming='independent_native_rank_trimming',
        ddp_schedule_adaptation='two_same_node_A100_compiled_global512_local256',
        validation_stream='root_only_continuous_global512',
        startup_rng='101_plus_rank_after_loaders_restore_exact_after_raw_replay')
    return value


def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),parity=PARITY,policy=POLICY,identity_policy=IDENTITY_POLICY))


def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']+16*2**20
