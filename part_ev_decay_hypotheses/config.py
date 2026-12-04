"""Locked explicit soft-prong combinations; one GH200/native-BN campaign."""
from copy import deepcopy
from part_ev_workspace.config import POLICY as _POLICY,PARITY as _PARITY,recipe
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import identity_policy
SCHEMA='part_ev_decay_hypotheses_v1'
STORAGE_POLICY='campaign_remaining_plus_reserve_aggregate_advisory_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='explicit_soft_prong_decay_hypotheses_v1',seed=101,
    native='full_noncompact_state_layerwise_width32_query64',slots=8,foreground=7,
    width=128,rounds=3,locality_rounds=[2,3],locality_coefficient=.5,mu=.001,
    radius_floor=.05,occupancy_scale=.1,pool_epsilon=1e-6,gram_epsilon=1e-8,
    physical_negative_m2_relative=2e-6,conservation_relative=1e-10,norm_epsilon=1e-5,
    slot_feature_width=264,slot_embedding=64,families={'pair':21,'nested':105,'twopair':105},
    candidate_chunk=32,pool_queries=2,key_width=16,fusion_width=715,
    background_conserved=True,mean_calibrated_null=True,selected=False,compact=False,
    initialization='isolated_rms1_seeds_xavier_only_final_zero_v1',
    precision='native_amp_half_head_linears_fp32_gru_output_fp64_physics_v1',
    evaluation_slices=dict(jet_pt_edges=[0,500,650,800,1000,None],
        multiplicity_edges=[1,16,32,64,96,129],closure='left_closed_right_open'))
COUNTS=dict(control=2327462,decay=2788358)
TASKS=[dict(architecture=a,run_id=r,seed=101,recipe='ranger_full_v1') for a,r in
    [('control','LW_STATE_EV_CONTROL'),('decay','DECAY_HYPOTHESES_STATE_EV_LAYERWISE')]]
PLATFORMS=dict(tigris=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,
    local_batch=512,workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python'))
POLICY,PARITY=deepcopy(_POLICY),deepcopy(_PARITY)
POLICY.update(full_validation_reader='native_finite_file_workers0',finite_file_events=100000)
PARITY.update(math_rtol=1e-9,math_atol=1e-10)
IDENTITY_POLICY=identity_policy(PARITY)
SCOPED_NATIVE=['part_ev_fullscale/model.py','part_ev_fullscale/optimizer.py',
    'part_ev_fullscale/checkpoint.py','part_ev_fullscale/data.py','part_ev_fullscale/protocol.py',
    'part_ev_message_study/model.py','part_ev_state_speed/model.py','part_ev_state_compare/model.py',
    'part_layerwise_screen/model.py','part_ev_screen/precision.py','part_ev_screen/data.py',
    'scripts/run_part_ev_screen.py','part_ev_decay_hypotheses/native.py','part_ev_decay_hypotheses/runtime.py',
    'part_ev_decay_hypotheses/engine.py','part_ev_decay_hypotheses/restart.py','part_ev_decay_hypotheses/precision.py',
    'part_ev_decay_hypotheses/metrics.py','part_ev_decay_hypotheses/evaluation.py',
    'particle_transformer/data/JetClass/JetClass_full.yaml']
def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,recipe=recipe(),parity=PARITY,identity_policy=IDENTITY_POLICY))
def arm_budget(p):return 51*(8*p+2**20)+3*(24*p+16*2**20)+5_000_000*48+64*2**20+2**30
def campaign_budget(control_mode='fresh'):
    if control_mode not in ('fresh','reuse'):raise ValueError('Explicit fresh/reuse control required')
    return POLICY['benchmark_bytes']+sum(arm_budget(v) for a,v in COUNTS.items() if control_mode=='fresh' or a!='control')
