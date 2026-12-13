"""Frozen relational experiment; no alternate solver or training arm."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE, digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_relational_template_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='relational_graph_template_v1',seed=101,
    native='full_noncompact_state_layerwise_width32_query64',width=128,hidden=64,
    feature_width=32,classes=10,atoms=8,background=True,relations=4,
    source_floor=.5,target_floor=.5,score_bound=2.,delta_min=.1,delta_span=.3,
    direction_epsilon=1e-4,atom_norm_min=1e-3,entropy=.25,outer_updates=8,sweeps=32,
    proximal=1.,pair_pseudocount=1/16,angular_scale=.4,class_batch=10,
    atom_features=42,atom_hidden=64,atom_width=32,context_width=32,fusion_width=108,
    score_hidden=64,selected=False,compact=False,auxiliary_loss=False,
    initialization='native_first_isolated_signed_qr_edge_noise_xavier_zero_output_v1',
    precision='native_neural_fp16_log_fp32_relation_summary_fp64_v1',
    checkpoint='eight_pure_outer_updates_separate_readout_nonreentrant_v1',
    trajectory='relational_template_trajectory_v1')
COUNTS=dict(control=2327462,candidate=2358233)
TENSORS=24  # added tensors; native inventory independently reconstructed
TASK=dict(architecture='candidate',run_id='RELATIONAL_GRAPH_TEMPLATE_STATE_EV_LAYERWISE',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],fixed_warmup=10,
    fixed_steps=40,validation_events=128000,validation_batch=512,inference_batch=256,
    inference_warmup=10,inference_steps=20,latency_warmup=10,latency_steps=100,
    checkpoint_interval=1000,heartbeat=100,max_seconds=18000,shutdown_margin=900,
    max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.90,margin=1.30,
    reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,max_resumes=8,
    bound_slack=2e-5,row_residual=1e-3,target_residual=2e-5,algebra_slack=1e-10,
    saturation_low=.01,saturation_high=.99,energy_near_zero=1e-10)
PARITY=dict(math_rtol=1e-8,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
    fit_rtol=2e-4,fit_atol=2e-5,forward_rtol=1e-5,forward_atol=1e-6,
    gradient_rtol=1e-4,gradient_atol=1e-5,active_rtol=2e-4,active_atol=2e-5,
    active_gradient_rtol=1e-3,active_gradient_atol=2e-4,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5,
    gradcheck_eps=1e-6,gradcheck_rtol=1e-3,gradcheck_atol=1e-5,directional_steps=[1e-4,1e-5,1e-6])
IDENTITY_POLICY=identity_policy(PARITY)
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,complete=30,report=60)
DEFAULT_ALLOCATION_HOURS=None
HEAD_LINEARS=('particle_hidden','particle_out','source_score','background_score','delta_score',
              'context','atom_hidden','atom_out','score_hidden','output')
PROFILE_SCOPES={'relational.views','relational.relations','relational.outer','relational.dense',
    'relational.polynomial','relational.sweeps','relational.readout','relational.recompute','backward','optimizer'}

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='layerwise',workers_per_rank=2,ddp_batchnorm='BatchNorm',evaluation_population=5000000)
    return row

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,tensors=TENSORS,task=TASK,recipe=recipe(),policy=POLICY,parity=PARITY,identity_policy=IDENTITY_POLICY))
def production_bytes(parameters=COUNTS['candidate']):
    return 4*(8*parameters+2*2**20)+3*(24*parameters+16*2**20)+5000000*48+256*2**20+64*2**20
def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
