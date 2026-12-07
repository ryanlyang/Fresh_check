"""Torch-free immutable science and single-GH200 execution contract."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE, digest
from part_ev_state_compare.identity import identity_policy

SCHEMA = 'part_ev_radiation_v1'
CLASSES = ['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
HEAD_LINEARS=('view_hidden','view_out','pair_hidden','pair_middle','pair_out','fusion_hidden','output')
SCIENCE = dict(version='soft_radiation_coherence_v1',seed=101,
    native='full_noncompact_state_layerwise_width32_query64',width=128,feature_width=32,
    axes=4,pairs=6,rounds=3,axis_sigma=.12,hardness=.02,seed_separation=.10,
    anchor=.25,softness=.10,smoothing=[.02,.08],separation_support=.05,
    fraction_support=.02,soft_support=.02,minimum_pt=1e-9,input_causal_rtol=1e-5,
    composite_causal_rtol=1e-12,pair_features=356,pair_tile=2,global_features=71,
    fusion_features=199,pool_beta=2.,selected=False,compact=False,auxiliary_loss=False,
    initialization='native_first_isolated_xavier_zero_output_v1',
    precision='native_fp16_neural_fp32_geometry_statistics_fp64_v1',
    antenna='d_ab_over_smoothed_endpoint_product_vs_additive',
    interpretation='antenna_inspired_discriminative_features_not_colour_graph_or_likelihood')
COUNTS = dict(control=2327462,radiation=2420976)
TASK = dict(architecture='radiation',run_id='SOFT_RADIATION_STATE_EV_LAYERWISE',
            seed=101,recipe='ranger_full_v1')
PLATFORM = dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,
    local_batch=512,workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY = dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],
    fixed_warmup=10,fixed_steps=40,validation_events=128000,validation_batch=512,
    inference_batch=256,inference_warmup=10,inference_steps=20,latency_warmup=10,
    latency_steps=100,checkpoint_interval=1000,heartbeat=100,max_seconds=18000,
    shutdown_margin=900,max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.90,
    margin=1.30,reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,
    probability_atol=1e-10,overlap_atol=1e-10,js_atol=1e-12,max_train_hours=480,max_evaluate_hours=24,max_resumes=8,
    audit_files_per_class=1,audit_fetches=2,audit_events_per_file_fetch=1000)
PARITY = dict(math_rtol=1e-8,math_atol=1e-9,math_gradient_rtol=1e-6,math_gradient_atol=1e-8,
    fit_rtol=2e-4,fit_atol=2e-5,forward_rtol=1e-5,forward_atol=1e-6,
    gradient_rtol=1e-4,gradient_atol=1e-5,active_rtol=2e-4,active_atol=2e-5,
    active_gradient_rtol=1e-3,active_gradient_atol=2e-4,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5)
IDENTITY_POLICY = identity_policy(PARITY)
MINUTES = dict(prepare=120,benchmark=330,summary=15,dispatch=30,report=60)

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='layerwise',workers_per_rank=2,ddp_batchnorm='BatchNorm',
               evaluation_population=5000000)
    return row

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
                       parity=PARITY,policy=POLICY,identity_policy=IDENTITY_POLICY))

def production_bytes(parameters=COUNTS['radiation']):
    return (4*(8*parameters+2*2**20)+3*(24*parameters+16*2**20)+5000000*48
            +256*2**20+64*2**20)

def budget():
    return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']


