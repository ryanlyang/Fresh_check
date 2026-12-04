"""Frozen scientific, numerical and one-GH200 execution contracts."""
from copy import deepcopy
from part_ev_workspace.config import POLICY as _POLICY, PARITY as _PARITY, recipe
from part_ev_fullscale.protocol import digest
from part_ev_state_compare.identity import identity_policy

SCHEMA = 'part_ev_class_hypothesis_v1'
STORAGE_POLICY = 'campaign_remaining_plus_reserve_aggregate_advisory_v1'
CLASSES = ['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE = dict(version='class_hypothesis_relational_readout_v1', classes=CLASSES,
    native='full_noncompact_state_layerwise_width32_query64', source_block=7,
    width=128, classes_count=10, roles=2, stages=2, heads=8, ffn_width=512,
    pair_width=32, receiver_chunk=64, head_group=2, zeta=.001, norm_epsilon=1e-5,
    dropout=0., selected=False, compact=False, seed=101,
    initialization='isolated_xavier_only_final_score_zero_v1',
    precision='fp16_linears_fp32_reductions_final_score_fp32_v1')
COUNTS = dict(control=2327462, hypothesis=2826662)
TASKS = [dict(architecture=k,run_id=r,seed=101,recipe='ranger_full_v1') for k,r in
    [('control','LW_STATE_EV_CONTROL'),('hypothesis','CLASS_HYPOTHESIS_STATE_EV_LAYERWISE')]]
PLATFORMS = dict(tigris=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,
    local_batch=512,workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python'))
POLICY, PARITY = deepcopy(_POLICY), deepcopy(_PARITY)
POLICY.update(full_validation_reader='native_finite_file_workers0',finite_file_events=100000)
PARITY.update(math_rtol=1e-9,math_atol=1e-10)
IDENTITY_POLICY=identity_policy(PARITY)
SCOPED_NATIVE = ['part_ev_fullscale/model.py','part_ev_fullscale/optimizer.py',
    'part_ev_fullscale/checkpoint.py','part_ev_fullscale/data.py',
    'part_ev_fullscale/protocol.py','part_ev_message_study/model.py',
    'part_ev_state_speed/model.py','part_ev_state_compare/model.py',
    'part_layerwise_screen/model.py','part_ev_screen/precision.py',
    'part_ev_screen/data.py','scripts/run_part_ev_screen.py',
    'part_ev_class_hypothesis/model.py','part_ev_class_hypothesis/runtime.py',
    'part_ev_class_hypothesis/engine.py','part_ev_class_hypothesis/restart.py',
    'part_ev_class_hypothesis/precision.py','part_ev_class_hypothesis/metrics.py',
    'particle_transformer/data/JetClass/JetClass_full.yaml']

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,recipe=recipe(),parity=PARITY,identity_policy=IDENTITY_POLICY))

def arm_budget(parameters):
    return 51*(8*parameters+2**20)+3*(24*parameters+16*2**20)+5_000_000*48+64*2**20+2**30

def campaign_budget(control_mode='fresh'):
    if control_mode not in ('fresh','reuse'): raise ValueError('Explicit fresh or reuse control required')
    return POLICY['benchmark_bytes']+sum(arm_budget(v) for k,v in COUNTS.items()
        if control_mode=='fresh' or k!='control')
