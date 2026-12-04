"""Locked four-mode classifier and full two-A100 SPORC experiment."""
from copy import deepcopy
from part_ev_workspace.config import POLICY as _POLICY, PARITY as _PARITY, recipe
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_modes_v1'
STORAGE_POLICY='campaign_remaining_plus_reserve_aggregate_advisory_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='four_mode_cosine_state_layerwise_v1',width=128,classes=CLASSES,
    modes=4,epsilon=1e-6,scale_min=1.,scale_span=63.,initial_scale=16.,
    aggregation='logsumexp_modes_minus_log_K_then_class_bias',
    initialization='four-mode-cosine-v1_cpu_fp64_signed_reduced_qr',
    precision='whole_head_fp32_autocast_disabled_native_body_unchanged',
    loss='ordinary_ten_class_ce',seed=101,head='replace_final_affine_only',
    native='full_noncompact_state_layerwise_width32_query64',selected=False,compact=False)
COUNTS=dict(control=2327462,modes=2331303)
TASKS=[dict(architecture=a,run_id=r,seed=101,recipe='ranger_full_v1') for a,r in
    [('control','LW_STATE_EV_CONTROL'),('modes','MULTIMODE_STATE_EV_LAYERWISE')]]
PLATFORMS=dict(sporc=dict(machine='x86_64',partition='tier3',gpu='a100',gpus=2,
    local_batch=256,workers=1,threads=2,cpus=8,memory_gib=128,batchnorm='SyncBatchNorm',
    python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python'))
POLICY,PARITY=deepcopy(_POLICY),deepcopy(_PARITY)
POLICY.update(full_validation_reader='native_finite_file_workers0',finite_file_events=100000,
    rank_rng='101_plus_rank_after_loader_setup',world_size=2,mode_diagnostic_batches=16)
PARITY.update(math_rtol=1e-9,math_atol=1e-10)
IDENTITY_POLICY=identity_policy(PARITY)
# Disposable initial-feature admission only; no production warmup or new bounds.
IDENTITY_PROBE_POLICY=dict(version='fixed_warmup_exact_restore_identity_v1',
    warmup_trials=['native_warmup','modes_warmup'],warmup_forward_backward_per_model=1,
    measurement_trials=['native_a','modes_a','native_b','modes_b'],
    comparisons=dict(native_repeat=['native_a','native_b'],modes_repeat=['modes_a','modes_b'],
        native_vs_modes=['native_a','modes_a'],native_vs_modes_repeat=['native_b','modes_b']),
    fixture_global_events=8,particles=11,optimizer_steps=0,
    start='exact_full_weights_buffers_rank_rng_trimmer_and_cleared_gradients',
    loss='common_z_float_square_mean',bounds='unchanged_PARITY',cold_features='descriptive_only',
    retries=0,production_warmup=False)
ACTIVE_PROBE_POLICY=dict(version='sporc_modes_active_restored_repeat_v1',
    warmup=['reference_warmup','fast_warmup'],trials=['reference_a','fast_a','reference_b','fast_b'],
    comparisons=dict(reference_repeat=['reference_a','reference_b'],fast_repeat=['fast_a','fast_b'],
        reference_vs_fast=['reference_a','fast_a'],reference_vs_fast_repeat=['reference_b','fast_b']),
    global_events=4,particles=3,loss='ten_class_cross_entropy',optimizer_steps=0,retries=0,
    production_warmup=False,bounds='unchanged_PARITY',
    restore='full_state_rank_rng_trimmers_clear_gradients',
    execution='two_rank_syncbn_local_gradients_without_ddp_reducer')
SCOPED_NATIVE=['part_ev_fullscale/model.py','part_ev_fullscale/optimizer.py',
    'part_ev_fullscale/checkpoint.py','part_ev_fullscale/data.py','part_ev_fullscale/protocol.py',
    'part_ev_message_study/model.py','part_ev_state_speed/model.py','part_ev_state_compare/model.py',
    'part_layerwise_screen/model.py','part_ev_screen/precision.py','part_ev_screen/data.py',
    'scripts/run_part_ev_screen.py','part_ev_modes/runtime.py','part_ev_modes/engine.py',
    'part_ev_modes/restart.py','part_ev_modes/metrics.py','part_ev_modes/precision.py',
    'part_ev_modes/native.py','particle_transformer/data/JetClass/JetClass_full.yaml']

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,recipe=recipe(),parity=PARITY,
                                     identity_policy=IDENTITY_POLICY,identity_probe_policy=IDENTITY_PROBE_POLICY,
                                     active_probe_policy=ACTIVE_PROBE_POLICY))

def arm_budget(p):
    return 51*(8*p+2**20)+3*(24*p+16*2**20)+5_000_000*48+64*2**20+2**30

def campaign_budget(control_mode='fresh'):
    if control_mode not in ('fresh','reuse'):raise ValueError('Explicit control policy required')
    return POLICY['benchmark_bytes']+sum(arm_budget(p) for a,p in COUNTS.items()
        if control_mode=='fresh' or a!='control')
