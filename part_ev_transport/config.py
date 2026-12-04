"""Frozen last-four relaxed transport on all-eight, noncompact LW State-EV."""
from copy import deepcopy
from part_ev_workspace.config import POLICY as _POLICY, PARITY as _PARITY, recipe
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_transport_v1'
STORAGE_POLICY='campaign_remaining_plus_reserve_aggregate_advisory_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='relaxed_transport_last4_state_layerwise_v1',seed=101,
    native='full_noncompact_state_layerwise_width32_query64',width=128,heads=8,
    blocks=[4,5,6,7],state_blocks=list(range(8)),budget_hidden=32,budget_floor=.05,
    iterations=5,epsilon=1.,tau=1.,mixture_initial=.1,head_chunk=2,
    norm_epsilon=1e-5,selected=False,compact=False,
    initialization='isolated_xavier_w1_normal002_w2_gate01_v1',
    precision='native_observed_P0_fp32_solver_budget_output_v1',
    dropout='one_native_mask_shared_by_values_EV_and_State_EV',
    evaluation_slices=dict(jet_pt_edges=[0,500,650,800,1000,None],
        multiplicity_edges=[1,16,32,64,96,129],closure='left_closed_right_open'))
COUNTS=dict(control=2327462,transport=2361414)
TASKS=[dict(architecture=a,run_id=r,seed=101,recipe='ranger_full_v1') for a,r in
    [('control','LW_STATE_EV_CONTROL'),('transport','TRANSPORT_STATE_EV_LAYERWISE')]]
PLATFORMS=dict(tigris=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,
    local_batch=512,workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python'))
POLICY,PARITY=deepcopy(_POLICY),deepcopy(_PARITY)
POLICY.update(full_validation_reader='native_finite_file_workers0',finite_file_events=100000)
PARITY.update(math_rtol=1e-9,math_atol=1e-10)
IDENTITY_POLICY=identity_policy(PARITY)
IDENTITY_PROBE_POLICY=dict(version='gh200_restored_native_repeat_v1',warmups_per_model=1,
    warmup_trials=['native_warmup','candidate_warmup'],
    measured_trials=['native_a','candidate_a','native_b','candidate_b'],
    comparisons=dict(native_repeat=['native_a','native_b'],candidate_repeat=['candidate_a','candidate_b'],
        native_vs_candidate=['native_a','candidate_a'],native_vs_candidate_repeat=['native_b','candidate_b']),
    optimizer_steps=0,retries=0,batch=8,particles=9,
    restore='exact_full_state_rank_rng_trimmer_clear_gradients',
    identity_path='forced_native_context_only',production_warmup=False)
SCOPED_NATIVE=['part_ev_fullscale/model.py','part_ev_fullscale/optimizer.py',
    'part_ev_fullscale/checkpoint.py','part_ev_fullscale/data.py','part_ev_fullscale/protocol.py',
    'part_ev_message_study/model.py','part_ev_state_speed/model.py','part_ev_state_compare/model.py',
    'part_layerwise_screen/model.py','part_ev_screen/precision.py','part_ev_screen/data.py',
    'scripts/run_part_ev_screen.py','part_ev_transport/native.py','part_ev_transport/runtime.py',
    'part_ev_transport/engine.py','part_ev_transport/restart.py','part_ev_transport/precision.py',
    'part_ev_transport/metrics.py','part_ev_transport/evaluation.py',
    'particle_transformer/data/JetClass/JetClass_full.yaml']

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,recipe=recipe(),parity=PARITY,
    identity_policy=IDENTITY_POLICY,identity_probe=IDENTITY_PROBE_POLICY))

def arm_budget(parameters):
    return 51*(8*parameters+2**20)+3*(24*parameters+16*2**20)+5_000_000*48+64*2**20+2**30

def campaign_budget(control_mode='fresh'):
    if control_mode not in ('fresh','reuse'):raise ValueError('Explicit fresh or reuse control required')
    return POLICY['benchmark_bytes']+sum(arm_budget(v) for k,v in COUNTS.items()
        if control_mode=='fresh' or k!='control')
