"""Torch-free, candidate-only science with fixed eight-day allocations."""
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
from part_ev_fullscale.protocol import digest

SCHEMA='part_ev_frontier_sporc_v1'
REGISTRY={
    'grammar':('part_ev_shower_grammar','grammar','Latent shower grammar'),
    'template':('part_ev_class_template','template','Distributional class-template matching'),
    'manybody':('part_ev_manybody','manybody','Factorized many-particle interactions'),
    'frames':('part_ev_reference_frames','frames','State-adaptive physical reference frames')}
SUBMISSION_ORDER=tuple(REGISTRY)


def head_key(method,name):
    """Pure parameter classification for CPU controllers/admission, no Torch import."""
    if method=='grammar':return name.startswith('mod.shower_grammar.')
    if method=='template':return name.startswith('mod.class_template.')
    if method=='manybody':return '.many_body.' in name
    if method=='frames':return name.startswith('mod.reference_frames.') or '.frame_bias.' in name or name.endswith('.frame_output')
    raise ValueError('Unknown SPORC candidate')


RESOURCES=dict(machine='x86_64',partition='tier3',gpu='a100',gpus=2,local_batch=256,
    workers=1,threads=2,cpus=8,memory_gib=128,batchnorm='SyncBatchNorm',
    python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python')
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,report=60)
ALLOCATION=dict(train_hours=192,shutdown_margin_seconds=3600,max_resumes=8,
    continuation='reviewed_complete_rank_state_not_selected_weights',automatic_segments=False,
    incomplete_exit=75,full_schedule_required_for_evaluation=True)


def configuration(method):
    if method not in REGISTRY:raise ValueError('Unknown SPORC candidate')
    package,arm,title=REGISTRY[method];source=import_module(package+'.config')
    resources=deepcopy(RESOURCES)
    if method=='grammar':resources.update(cpus=16,tree_workers_per_rank=4)
    policy=deepcopy(source.POLICY)
    policy.update(world_size=2,local_batch=256,benchmark_bytes=4*2**30,
        ddp_find_unused_parameters=False,grammar_zero_dependency=method=='grammar',
        train_allocation_hours=192,train_shutdown_margin=3600,shutdown_margin=900,
        host_memory_fraction=.80,allocation_growth_bytes=64*2**20,max_unsupported_fraction=.001)
    recipe=source.recipe()
    recipe.update(workers_per_rank=1,ddp_batchnorm='SyncBatchNorm',
        ddp_trimming='independent_native_rank_trimming',
        ddp_schedule_adaptation='two_same_node_A100_global512_local256',
        validation_stream='root_only_continuous_global512',
        startup_rng='101_plus_rank_after_loaders_restore_exact_after_raw_replay')
    science=dict(source_package=package,source_science_sha256=source.science_hash(),source=deepcopy(source.SCIENCE),
        execution='two_A100_SyncBatchNorm_full_ranger_v1',allocation=ALLOCATION,
        grammar_zero_dependency='zero_scalar_parameter_edges_for_singleton_DDP_no_math_or_RNG_change' if method=='grammar' else None,
        candidate_only=True,control='disposable_benchmark_only',cross_platform_checkpoint_transfer=False)
    task=deepcopy(source.TASK)
    return SimpleNamespace(method=method,source_package=package,source_arm=arm,title=title,source=source,
        SCHEMA=SCHEMA,SCIENCE=science,TASK=task,COUNTS=dict(control=2327462,candidate=source.COUNTS[arm]),
        RESOURCES=resources,POLICY=policy,PARITY=deepcopy(source.PARITY),ALLOCATION=deepcopy(ALLOCATION),
        recipe=lambda:deepcopy(recipe),science_hash=lambda:digest(dict(schema=SCHEMA,science=science,
            recipe=recipe,resources=resources,policy=policy,parity=source.PARITY)),
        budget=lambda:source.production_bytes()+policy['benchmark_bytes']+policy['source_bytes']+
            (source.POLICY['backend_bytes'] if method=='grammar' else 0))
