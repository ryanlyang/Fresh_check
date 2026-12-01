"""Locked model, full training recipe, precision and two-A100 execution."""
from copy import deepcopy
from part_ev_workspace.config import POLICY as _POLICY, PARITY as _PARITY, recipe
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import identity_policy

SCHEMA = 'part_ev_depth_routing_v1'
STORAGE_POLICY = 'campaign_remaining_plus_reserve_aggregate_advisory_v1'
CLASSES = ['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE = dict(version='selective_delta_depth_routing_v1', width=128, heads=4,
    key_width=16, value_width=32, groups=[[1,2],[3,4],[5,6]],
    sites=[3,4,5,6,7,8], available=[1,1,2,2,3,3], norm_epsilon=1e-5,
    history='sum_native_output_minus_actual_cast_routed_input_fp32',
    source='shared_nonaffine_key_ln_raw_signed_values_biasfree_kv',
    null='fixed_zero_score_zero_value_never_renormalize_nonnull',
    initialization='isolated_xavier_zero_six_outputs_halfnull_priors_v1',
    precision='fp32_sensitive_and_output_fp16_qkv_native_hidden_dtype_v1',
    checkpoint_sources=True, checkpoint_consumers=True, dropout=0., seed=101,
    native='full_noncompact_state_layerwise_width32_query64', selected=False, compact=False)
COUNTS = dict(control=2327462, routing=2501270)
TASKS = [dict(architecture=k, run_id=r, seed=101, recipe='ranger_full_v1') for k,r in
    [('control','LW_STATE_EV_CONTROL'),('routing','DEPTH_ROUTING_STATE_EV_LAYERWISE')]]
PLATFORMS = dict(sporc=dict(machine='x86_64',partition='tier3',gpu='a100',gpus=2,
    local_batch=256,workers=1,threads=2,cpus=8,memory_gib=128,batchnorm='SyncBatchNorm',
    python='/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python'))
POLICY, PARITY = deepcopy(_POLICY), deepcopy(_PARITY)
POLICY.update(full_validation_reader='native_finite_file_workers0',finite_file_events=100000,
    rank_rng='101_plus_rank_after_loader_setup', world_size=2)
PARITY.update(math_rtol=1e-9,math_atol=1e-10)
IDENTITY_POLICY=identity_policy(PARITY)
SCOPED_NATIVE = ['part_ev_fullscale/model.py','part_ev_fullscale/optimizer.py',
    'part_ev_fullscale/checkpoint.py','part_ev_fullscale/data.py',
    'part_ev_fullscale/protocol.py','part_ev_message_study/model.py',
    'part_ev_state_speed/model.py','part_ev_state_compare/model.py',
    'part_layerwise_screen/model.py','part_ev_screen/precision.py',
    'part_ev_screen/data.py','scripts/run_part_ev_screen.py',
    'part_ev_depth_routing/runtime.py','part_ev_depth_routing/engine.py',
    'part_ev_depth_routing/restart.py','part_ev_depth_routing/metrics.py',
    'part_ev_depth_routing/precision.py','part_ev_depth_routing/native.py',
    'particle_transformer/data/JetClass/JetClass_full.yaml']

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,recipe=recipe(),parity=PARITY,
                       identity_policy=IDENTITY_POLICY))

def arm_budget(parameters):
    return 51*(8*parameters+2**20)+3*(24*parameters+16*2**20)+5_000_000*48+64*2**20+2**30

def campaign_budget(control_mode='fresh'):
    if control_mode not in ('fresh','reuse'):raise ValueError('Explicit fresh or reuse control required')
    return POLICY['benchmark_bytes']+sum(arm_budget(v) for k,v in COUNTS.items()
        if control_mode=='fresh' or k!='control')
