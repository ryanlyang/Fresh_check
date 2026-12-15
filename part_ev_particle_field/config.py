"""Torch-free, frozen scientific and one-GH200 execution authority."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE,digest
from .amp_policy import PROFILE as AMP_GRADIENT_POLICY
from .forward_policy import PROFILE as AMP_FORWARD_POLICY

SCHEMA='part_ev_particle_field_v3'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='particle_field_chebyshev_fourier_v1',seed=101,width=128,depth=12,
    channels=32,eta_modes=8,phi_frequencies=16,real_modes=264,rank=8,ffn=384,
    input_channels=[2,17,4,1],input_order='features_points_asinh_px_py_pz_E',eta_scale=.3,
    local_radius=.2,local_receiver_tile=32,momentum_scale_gev=20.,energy_floor_gev=1.,uniform_floor=.25,
    epsilon=1e-5,dropout=.1,residual_scale='1/sqrt(24)',return_scale='1/264',
    basis_order='eta_major_0_c1_s1_to_c16_s16',filter_axes='measure_frequency_rank_receiver_eta_source_eta',
    phase='analysis_cos_minus_i_sin_multiplier_R_plus_i_I',
    initialization='lexicographic_private_cpu_xavier_per_measure_normal_0.1_sqrt8_seed101_v1',
    precision='scalar_fp16_field_fp32_geometry_amplitude_fp64_v1',
    checkpoint='twelve_nonreentrant_blocks_rng_preserved_forward_local_geometry',
    trajectory='particle_field_trajectory_v1',auxiliary_loss=False)
COUNTS=dict(control=2327462,candidate=2458763)
TENSORS=227
TASK=dict(architecture='candidate',run_id='PARTICLE_FIELD_OPERATOR_RANGER',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='candidate_RMS_reference_BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],fixed_warmup=10,
    fixed_steps=40,validation_events=128000,validation_batch=512,inference_batch=256,
    inference_warmup=10,inference_steps=20,latency_warmup=10,latency_steps=100,
    checkpoint_interval=1000,heartbeat=100,max_seconds=18000,shutdown_margin=900,
    max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.90,margin=1.30,
    reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,max_resumes=8,
    measure_sum_atol=2e-5,denominator_slack=1e-5,support_slack=2e-5,
    saturation_low=.01,saturation_high=.99,coefficient_near_zero=1e-6,eta_tail_abs=.9)
PARITY=dict(math_rtol=1e-8,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
    active_rtol=2e-5,active_atol=2e-6,active_gradient_rtol=2e-4,active_gradient_atol=2e-5,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5,
    gradcheck_eps=1e-6,gradcheck_rtol=1e-3,gradcheck_atol=1e-5,
    directional_steps=[1e-4,1e-5,1e-6],cancellation='rounded_operands_absolute_summand_envelope_v1')
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,complete=30,report=60)
DEFAULT_ALLOCATION_HOURS=None
PROFILE_SCOPES={'particle_field.geometry','particle_field.basis','particle_field.measures',
    'particle_field.analysis','particle_field.filter','particle_field.return','particle_field.local',
    'particle_field.normalization','particle_field.block','particle_field.ffn','particle_field.readout',
    'particle_field.recompute','backward','optimizer'}

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='absent',workers_per_rank=2,ddp_batchnorm=PLATFORM['batchnorm'],evaluation_population=5000000)
    return row

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,tensors=TENSORS,task=TASK,recipe=recipe(),policy=POLICY,parity=PARITY,amp_gradient_policy=AMP_GRADIENT_POLICY,amp_forward_policy=AMP_FORWARD_POLICY))
def production_bytes(parameters=COUNTS['candidate']):
    return 4*(8*parameters+2*2**20)+3*(24*parameters+16*2**20)+5000000*48+256*2**20+64*2**20
def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
