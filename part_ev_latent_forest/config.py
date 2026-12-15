"""Frozen weighted-root forest science and unchanged reference optimization."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE,digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_latent_forest_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='latent_forest_dependence_v1',seed=101,
    native='full_noncompact_state_layerwise_width32_query64',width=128,hidden=64,
    value_width=32,affinity_width=16,joint_width=16,node_width=98,fusion_width=238,
    graphs=1,angular_scale=.4,geometry_bound=4.,score_bound=8.,edge_floor=1e-4,
    direction_epsilon=.1,root_base=.5,root_span=1.,root_gauge='valid_mean_one',
    alpha_min=.125,alpha_max=256.,alpha_initial=32.,pair_pseudocount=1.,
    root_kernel='symmetric_whitened_cholesky_identity_solve',root_assignment='inverse_A_Q',
    dependence=['rooted_forest_entropy','root_count_variance','distinct_joint_root_feature_moment'],
    checkpoint='one_pure_nonreentrant_core_early_stop_disabled',
    precision='native_neural_fp16_scalar_norm_output_fp32_forest_pool_fp64_v1',
    initialization='native_first_isolated_xavier_zero_final_output_v1',
    trajectory='latent_forest_trajectory_v1',selected=False,compact=False,auxiliary_loss=False)
COUNTS=dict(control=2327462,forest=2383690)
TENSORS=23
TASK=dict(architecture='forest',run_id='LATENT_FOREST_CONNECTIVITY_STATE_EV_LAYERWISE',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],fixed_warmup=10,
    fixed_steps=40,validation_events=128000,validation_batch=512,inference_batch=256,
    inference_warmup=10,inference_steps=20,latency_warmup=10,latency_steps=100,
    checkpoint_interval=1000,heartbeat=100,max_seconds=18000,shutdown_margin=900,
    max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.90,margin=1.30,
    reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,max_resumes=8,
    solve_residual=1e-10,skew=1e-12,probability=1e-10,conservation=1e-9,summary_slack=1e-10)
PARITY=dict(math_rtol=1e-8,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
    forward_rtol=1e-5,forward_atol=1e-6,gradient_rtol=1e-4,gradient_atol=1e-5,
    active_rtol=2e-4,active_atol=2e-5,active_gradient_rtol=1e-3,active_gradient_atol=2e-4,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5,
    gradcheck_eps=1e-6,gradcheck_rtol=1e-3,gradcheck_atol=1e-5,directional_steps=[1e-4,1e-5,1e-6])
IDENTITY_POLICY=identity_policy(PARITY)
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,complete=30,report=60)
DEFAULT_ALLOCATION_HOURS=None
HEAD_LINEARS=('particle_hidden','particle_out','affinity','root_score','alpha_score','joint_feature',
              'node_hidden','node_out','context','fusion','output')
PROFILE_SCOPES={'forest.core','forest.factor','forest.solve','forest.joint','forest.health','forest.recompute','backward','optimizer'}

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='layerwise',workers_per_rank=2,ddp_batchnorm='BatchNorm',evaluation_population=5000000)
    return row

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,tensors=TENSORS,task=TASK,recipe=recipe(),policy=POLICY,parity=PARITY,identity_policy=IDENTITY_POLICY))

def production_bytes(parameters=COUNTS['forest']):
    return 4*(8*parameters+2*2**20)+3*(24*parameters+16*2**20)+5000000*48+256*2**20+64*2**20

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
