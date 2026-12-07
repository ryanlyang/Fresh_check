"""Torch-free scientific identity and one-GH200 full-schedule contract."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE,digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_manybody_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='bounded_distinct_sender_raw_rms_v1',seed=101,
    native='full_noncompact_all_eight_state_layerwise_rank32',blocks=[6,7],
    chunks=[64,64,64,64,64,64,16,16],width=128,rank=32,heads=8,head_width=16,
    factors=3,role_width=32,score_bound=.5,construction_orders=[1,2,3],
    body_orders=[2,3,4],tuple_convention='ordered_injective_senders_excluding_receiver',
    normalization='actual_b1_power_sums_and_guarded_supported_tuple_mass',
    views='raw_and_nonaffine_rms_family_balanced',rms_epsilon=1e-4,reliability_epsilon=.001,
    readout_widths=[192,192,64],initialization='native_first_isolated_xavier_factor_zero_score_readouts_v1',
    checkpoint='pure_fused_state_tile_nonreentrant_no_rng_draws',selected=False,compact=False,
    auxiliary_loss=False,precision='native_amp_projections_fp32_distinct_moments_readouts_v1')
COUNTS=dict(control=2327462,manybody=2449014)
TASK=dict(architecture='manybody',run_id='FACTORIZED_MANYBODY_STATE_EV_LAYERWISE',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],fixed_warmup=10,
    fixed_steps=40,validation_events=128000,validation_batch=512,inference_batch=256,
    inference_warmup=10,inference_steps=20,latency_warmup=10,latency_steps=100,
    checkpoint_interval=1000,heartbeat=100,max_seconds=18000,shutdown_margin=900,
    max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.90,margin=1.30,
    reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,bound_slack=2e-5,
    sum_slack=5e-6,max_train_hours=480,max_evaluate_hours=24,max_resumes=8)
PARITY=dict(math_rtol=1e-9,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
    fit_rtol=1e-4,fit_atol=1e-5,forward_rtol=1e-5,forward_atol=1e-6,
    gradient_rtol=1e-4,gradient_atol=1e-5,active_rtol=3e-4,active_atol=1e-4,
    active_gradient_rtol=1e-3,active_gradient_atol=2e-4,
    amp_forward_rtol=2e-3,amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5)
IDENTITY_POLICY=identity_policy(PARITY)
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,report=60)
SENSITIVE={'roles','weights','powers','moments','masses','means','reliability','rms','readout','head_sum'}

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='layerwise',workers_per_rank=2,ddp_batchnorm='BatchNorm',
        evaluation_population=5000000,validation_stream='separate_continuous_single_gpu_stream',
        ddp_trimming='native_single_gpu_SequenceTrimmer',
        ddp_schedule_adaptation='single_gpu_no_ddp_full_global_batch',
        startup_rng='seed101_after_loader_iterators_restore_saved_after_raw_replay')
    return row

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),policy=POLICY,
                       parity=PARITY,identity_policy=IDENTITY_POLICY))

def production_bytes(parameters=COUNTS['manybody']):
    return 4*(8*parameters+2**20)+3*(24*parameters+16*2**20)+5000000*48+320*2**20

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
