"""Torch-free frozen science, numerical bounds, exposure and owned resources."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE,digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_reference_frames_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
PHYS=dict(causal_relative=1e-5,energy_epsilon=1e-9,rho_lo=1/1024**2,rho_hi=1/512**2,
    rho_roundoff=1e-12,negative_energy_roundoff=1e-12,z_sum_atol=1e-10,h_roundoff=1e-6,
    cosine_roundoff=2e-6,eps_z=1e-8,eps_direction=1e-6,gamma_scale=1024.,energy_scale=2048.,
    coefficient_floor=.05,coefficient_span=.90,score_bound=4.)
SCIENCE=dict(version='complementary_state_frames_two_stage_v1',seed=101,
    native='full_noncompact_all_eight_state_layerwise_rank32_query64',
    stages={'after4':[4,5],'after6':[6,7]},frames=2,scorer=[384,64,1],encoder=[18,32,32],
    query_chunk=64,physical_core='gpu_fp64_roundoff_proxy_observer_blend_v1',
    complement='fp32_sigmoid_then_fp64_complement_before_positive_sums',
    feature_order=['ell_i','ell_j','balance','z_sum','distance','log_distance','h_i','h_j','a_i','a_j',
        'c_i','c_j','energy_fraction','support','composite_weight','jet_weight','log_gamma','log_S'],
    feedback='one_native_attention_and_dropout_EV_plus_State_plus_frame',bias_bound=1.,
    frame_pool='shared_nonlinear_encoder_then_mean_not_mean_observer',
    physical_inputs='unchanged_px_py_pz_E_numerical_proxy_only_in_new_branch',
    tracking='unchanged_detector_frame_native_inputs',selected=False,compact=False,auxiliary_loss=False,
    precision='fp32_scorer_bias_value_fp64_physics_native_amp_encoder_v1',
    checkpoint='nonreentrant_feature_and_bias_chunks_explicit_arguments',
    initialization='isolated_cpu_xavier_scorers_encoders_four_zero_bias_value_heads')
COUNTS=dict(control=2327462,frames=2397640)
TASK=dict(architecture='frames',run_id='ADAPTIVE_REFERENCE_FRAMES_STATE_EV_LAYERWISE',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],fixed_warmup=10,fixed_steps=40,
    validation_events=128000,validation_batch=512,inference_batch=256,inference_warmup=10,inference_steps=20,
    latency_warmup=10,latency_steps=100,checkpoint_interval=1000,heartbeat=100,max_seconds=18000,
    shutdown_margin=900,max_skip_fraction=.05,max_unsupported_fraction=.001,memory_fraction=.90,
    host_memory_fraction=.80,margin=1.30,reserve_bytes=4*2**30,benchmark_bytes=2*2**30,
    source_bytes=256*2**20,max_train_hours=480,max_evaluate_hours=24,max_resumes=8,allocation_growth_bytes=64*2**20)
PARITY=dict(math_rtol=1e-9,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
    forward_rtol=1e-5,forward_atol=1e-6,gradient_rtol=1e-4,gradient_atol=1e-5,
    active_rtol=1e-5,active_atol=1e-6,active_gradient_rtol=1e-4,active_gradient_atol=1e-5,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5)
IDENTITY_POLICY=identity_policy(PARITY)
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,report=60)
FP32_OUTPUTS={f'mod.reference_frames.{s}.{n}' for s in ('after4','after6') for n in ('score1','score2')}
FP32_OUTPUTS|={f'mod.blocks.{i}.attn.attention.frame_bias' for i in range(4,8)}
SENSITIVE={f'{s}.{n}':dtype for s in ('after4','after6') for n,dtype in
    [('scorer','torch.float32'),('composites','torch.float64'),('observer','torch.float64'),
     ('boost','torch.float64'),('derived','torch.float64'),('pair_features','torch.float32'),('encoder_output','torch.float32')]}
SENSITIVE.update({f'block{i}.{n}':'torch.float32' for i in range(4,8) for n in ('bias','value')})
PROFILE_SCOPES={'native_model_forward','frames.scorer','frames.composites','frames.observer','frames.boost',
    'frames.derived','frames.pair_features','frames.encoder','frames.bias','frames.native_attention','frames.value','backward','optimizer'}
COUNT_KEYS=('jets','unsupported','inactive','singleton','zero_energy','proxy_lifted_particles','negative_energy_roundings')

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='layerwise',workers_per_rank=2,ddp_batchnorm='BatchNorm',evaluation_population=5000000,
        validation_stream='separate_continuous_single_gpu_stream',ddp_trimming='native_single_gpu_SequenceTrimmer',
        ddp_schedule_adaptation='single_gpu_no_ddp_full_batch',startup_rng='seed101_after_loader_iterators_restore_saved_after_raw_replay')
    return row

def science_hash():return digest(dict(science=SCIENCE,physics=PHYS,counts=COUNTS,task=TASK,recipe=recipe(),
    policy=POLICY,parity=PARITY,identity_policy=IDENTITY_POLICY,fp32_outputs=sorted(FP32_OUTPUTS),sensitive=SENSITIVE,
    profile_scopes=sorted(PROFILE_SCOPES),count_keys=COUNT_KEYS))

def production_bytes(parameters=COUNTS['frames']):
    return 4*(8*parameters+2**20)+3*(24*parameters+16*2**20)+5000000*48+320*2**20

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
