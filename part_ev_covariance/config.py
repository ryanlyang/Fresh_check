"""Torch-free immutable full-covariance science and one-GH200 contract."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE,digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_covariance_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
HEAD_LINEARS=('view_hidden','view_out','scorer','geometry_hidden','geometry_out',
              'statistics_hidden','statistics_out','fusion_hidden','output')
SCIENCE=dict(version='covariance_geometry_v1',seed=101,
    native='full_noncompact_state_layerwise_width32_query64',width=128,feature_width=32,
    uniform_fraction=.5,score_bound=2.,absolute_floor=2**-12,
    shrinkage_base=.05,shrinkage_support=.45,iterations=12,segment_steps=3,
    matrix_features=528,statistics_features=70,fusion_features=224,
    selected=False,compact=False,auxiliary_loss=False,
    initialization='native_first_isolated_xavier_zero_scorer_zero_final_output_v1',
    precision='native_fp16_neural_fp32_moments_matrix_fp64_v1',
    matrix_program='coupled_old_YZ_symmetric_newton_schulz_trace_scaled_v1',
    interpretation='contextual_feature_covariance_not_measurement_uncertainty_or_gaussian_likelihood')
COUNTS=dict(control=2327462,covariance=2450769)
TASK=dict(architecture='covariance',run_id='COVARIANCE_STATE_EV_LAYERWISE',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],
    fixed_warmup=10,fixed_steps=40,validation_events=128000,validation_batch=512,
    inference_batch=256,inference_warmup=10,inference_steps=20,latency_warmup=10,
    latency_steps=100,checkpoint_interval=1000,heartbeat=100,max_seconds=18000,
    shutdown_margin=900,max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.90,
    margin=1.30,reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,
    mass_atol=1e-12,support_atol=1e-10,trace_atol=1e-9,diagonal_atol=1e-12,
    skew_atol=1e-12,root_residual=1e-9,coupled_residual=1e-9,
    max_train_hours=480,max_evaluate_hours=24,max_resumes=8,
    audit_files_per_class=1,audit_fetches=2,audit_events_per_file_fetch=1000)
PARITY=dict(math_rtol=1e-9,math_atol=1e-10,math_gradient_rtol=1e-6,math_gradient_atol=1e-8,
    converged_root_relative=1e-9,frechet_relative=1e-6,frechet_absolute=1e-8,
    forward_rtol=1e-5,forward_atol=1e-6,gradient_rtol=1e-4,gradient_atol=1e-5,
    active_rtol=2e-4,active_atol=2e-5,active_gradient_rtol=1e-3,active_gradient_atol=2e-4,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5)
IDENTITY_POLICY=identity_policy(PARITY)
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,report=60)

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='layerwise',workers_per_rank=2,ddp_batchnorm='BatchNorm',evaluation_population=5000000)
    return row

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
                       parity=PARITY,policy=POLICY,identity_policy=IDENTITY_POLICY))

def production_bytes(parameters=COUNTS['covariance']):
    return (4*(8*parameters+2*2**20)+3*(24*parameters+16*2**20)+5000000*48+256*2**20+64*2**20)

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
