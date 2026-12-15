"""Torch-free frozen scientific and execution authority."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE, digest
from .amp_policy import PROFILE as AMP_GRADIENT_POLICY
from .restart_policy import PROFILE as RESTART_PROBE_POLICY

SCHEMA = 'part_ev_scalar_vector_v2'
CLASSES = ['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE = dict(version='coupled_scalar_vector_observer_v1', seed=101, width=128,
    vector_width=32, heads=8, depth=12, scalar_hidden=256, vector_hidden=64,
    query_chunk=32, dropout=.1, residual_scale='1/sqrt(24)', epsilon=1e-5,
    momentum_scale_gev=20., pair_bias='absent', vector_bias=False,
    input_channels=[2,17,4,1], components=['E','px','py','pz'],
    metric=[1,-1,-1,-1], observer=[1,0,0,0], beam=[0,0,0,1],
    initialization='lexicographic_private_cpu_xavier_seed101_v1',
    precision='scalar_fp16_vector_reductions_fp32_input_fp64_v1',
    auxiliary_loss=False, checkpoint='twelve_nonreentrant_blocks_rng_preserved')
COUNTS = dict(control=2327462, candidate=2472074)
TASK = dict(architecture='candidate', run_id='COUPLED_SCALAR_VECTOR_RANGER',
            seed=101, recipe='ranger_full_v1')
PLATFORM = dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,
    local_batch=512,workers=2,threads=4,cpus=12,memory_gib=128,
    batchnorm='candidate_RMS_reference_BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY = dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],
    fixed_warmup=10,fixed_steps=40,validation_events=128000,validation_batch=512,
    inference_batch=256,inference_warmup=10,inference_steps=20,latency_warmup=10,
    latency_steps=100,checkpoint_interval=1000,heartbeat=100,max_seconds=18000,
    shutdown_margin=900,max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.90,
    margin=1.30,reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,
    max_resumes=8,head_norm_slack=1e-4,logit_slack=1e-4,row_sum_atol=1e-5)
PARITY = dict(math_rtol=1e-8,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
    active_rtol=2e-5,active_atol=2e-6,active_gradient_rtol=2e-4,active_gradient_atol=2e-5,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5)
MINUTES = dict(prepare=120,benchmark=330,summary=15,dispatch=30,complete=30,report=60)
DEFAULT_ALLOCATION_HOURS = None  # Resolve live/reviewed ceiling; new launches require one full allocation.
PROFILE_SCOPES={'scalar_vector.block','scalar_vector.attention','scalar_vector.vector_linear','scalar_vector.scalar_norm',
    'scalar_vector.vector_norm','scalar_vector.scalar_projection','scalar_vector.logits','scalar_vector.softmax',
    'scalar_vector.value_sums','scalar_vector.ffn','scalar_vector.readout','scalar_vector.recompute','backward','optimizer'}

def recipe():
    value=deepcopy(RECIPE)
    value.update(pair_bias='absent',workers_per_rank=2,ddp_batchnorm=PLATFORM['batchnorm'],
                 evaluation_population=5000000)
    return value

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
                       parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,
                       restart_probe_policy=RESTART_PROBE_POLICY))

def production_bytes(parameters=COUNTS['candidate']):
    return (4*(8*parameters+2*2**20)+3*(24*parameters+16*2**20)+5000000*48
            +256*2**20+64*2**20)

def budget():
    return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
