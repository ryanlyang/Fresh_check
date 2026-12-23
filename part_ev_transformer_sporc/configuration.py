"""Prospective distributed execution; all mathematical definitions remain upstream."""
from copy import deepcopy
from importlib import import_module

METHODS={
 'measurement_axial':('Particle–measurement axial transformer',595,12,'PARTICLE_MEASUREMENT_AXIAL_TRANSFORMER_PLAN.md','evmeasurementaxial'),
 'sparse_code':('Competitive sparse-code updates',293,13,'COMPETITIVE_SPARSE_CODE_UPDATES_PLAN.md','evsparsecode'),
 'mixed_orthogonal':('Mixed orthogonal interaction attention',293,13,'MIXED_ORTHOGONAL_INTERACTION_ATTENTION_PLAN.md','evmixedorthogonal'),
 'reciprocal_refinement':('Reciprocal energy refinement',147,10,'RECIPROCAL_ENERGY_REFINEMENT_PLAN.md','evreciprocalrefinement'),
}

def configure(method,namespace):
    if method not in METHODS:raise ValueError('Unknown independent architecture')
    title,tensors,bns,plan,stem=METHODS[method];source='part_ev_'+method;package=source+'_sporc'
    C=import_module(source+'.config')
    amp_policy=deepcopy(C.AMP_GRADIENT_POLICY)
    if method=='mixed_orthogonal':
        # All A100 candidate/control cases passed this fixed scaling with the
        # original bounds. Native/Tigris qualification defaults remain scale1;
        # production forward, GradScaler and Ranger are unchanged on both ports.
        amp_policy.update(version='mixed_cayley_A100_scaled_probe_v2',fp16_probe_loss_scale=256)
    minutes=deepcopy(C.MINUTES)
    # Axial job 22237138 exhausted the old 165-minute evidence budget after
    # finishing candidate timing and only 1000/4200 control attempts. Allow
    # six hours prospectively, preserving every proof/window and the reserve.
    # Mixed job 22239902 stopped during control timing. The user explicitly
    # approved a four-hour SPORC retry on 2026-12-21; keep both full timing arms
    # and the same shutdown reserve. Native/Tigris defaults remain unchanged.
    minutes['benchmark']={'measurement_axial':360,'sparse_code':180,'mixed_orthogonal':240,'reciprocal_refinement':135}[method]
    platform=dict(machine='x86_64',partition='tier3',gpu='a100',gpus=2,local_batch=256,workers=1,
        threads=2,cpus=8,memory_gib=128,batchnorm='native_SyncBatchNorm_same_declared_padded_or_valid_pair_population',
        python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python')
    policy=dict(deepcopy(C.POLICY),world_size=2,local_batch=256,ddp_find_unused_parameters=False,
        gradient_as_bucket_view=True,benchmark_bytes=16*2**30,single_training_allocation=True,allow_segmented=False,
        max_seconds=minutes['benchmark']*60-C.POLICY['shutdown_margin'],
        source_serial_proof_bytes=2*2**30,raw_state_packets=96,raw_state_packet_bytes=128*2**20)
    geometry_policy=None
    if method in ('sparse_code','mixed_orthogonal'):
        from part_ev_native_geometry.policy import VERSION,POLICY_SHA256
        geometry_policy=VERSION
        policy['geometry_qualification']=dict(version=VERSION,policy_sha256=POLICY_SHA256)
    mass_policy=None
    if method in ('measurement_axial','sparse_code','mixed_orthogonal'):
        from part_ev_native_mass.policy import VERSION as MASS_VERSION,POLICY_SHA256 as MASS_SHA256
        mass_policy=MASS_VERSION
        policy['mass_qualification']=dict(version=MASS_VERSION,policy_sha256=MASS_SHA256)
    science=dict(architecture=deepcopy(C.SCIENCE),execution='same_node_two_A100_DDP_v1',global_batch=512,local_batch=256,
        normalization='CUDA_native_SyncBatchNorm_preserving_each_architecture_population_CPU_emulation_separate',
        rank_streams='native_disjoint_file_shards_one_worker_each_rank',trimming='native_independent_rank_populations',
        validation='rank0_continuous_global512_FP32',cross_platform_checkpoint_transfer=False,cross_platform_score_selection=False)
    task=dict(C.TASK,run_id=C.TASK['run_id']+'_SPORC')
    def recipe():
        row=C.recipe()
        row.update(workers_per_rank=1,ddp_batchnorm=platform['batchnorm'],ddp_trimming='independent_native_rank_trimming',
            ddp_schedule_adaptation='two_same_node_A100_global512_local256',validation_stream='root_only_continuous_global512',
            startup_rng='101_plus_rank_after_loaders_restore_exact_after_raw_replay')
        return row
    def science_hash():
        from part_ev_fullscale.protocol import digest
        return digest(dict(science=science,counts=C.COUNTS,task=task,recipe=recipe(),parity=C.PARITY,policy=policy,
            amp_gradient_policy=amp_policy,restart_probe_policy=C.RESTART_PROBE_POLICY))
    def production_bytes():
        p=C.COUNTS['candidate']
        # Shared full Ranger/model plus two RNG/loader/health records. No unbounded histories.
        return 4*(8*p+2*2**20)+3*(24*p+32*2**20)+5000000*48+320*2**20
    def budget():return production_bytes()+policy['benchmark_bytes']+policy['source_bytes']
    namespace.update(METHOD=method,TITLE=title,SOURCE_PACKAGE=source,PACKAGE=package,JOB_STEM=stem+'_sporc',
        PLAN=plan,SCHEMA=package+'_v1',SCIENCE=science,COUNTS=deepcopy(C.COUNTS),TASK=task,PLATFORM=platform,
        POLICY=policy,PARITY=deepcopy(C.PARITY),MINUTES=minutes,GRADIENT_TENSORS=tensors,BN_MODULES=bns,
        AMP_GRADIENT_POLICY=amp_policy,RESTART_PROBE_POLICY=deepcopy(C.RESTART_PROBE_POLICY),
        GEOMETRY_POLICY=geometry_policy,MASS_POLICY=mass_policy,
        DATA_CONFIG_SHA256=C.DATA_CONFIG_SHA256,DATA_CONFIG_LF_SHA256=C.DATA_CONFIG_LF_SHA256,
        PROFILE_SCOPES=deepcopy(C.PROFILE_SCOPES),recipe=recipe,science_hash=science_hash,
        production_bytes=production_bytes,budget=budget,DEFAULT_ALLOCATION_HOURS=None)
