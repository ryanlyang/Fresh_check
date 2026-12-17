"""Torch-free prospective scientific, numerical and execution contract."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE, digest

SCHEMA='part_ev_sparse_code_v2'
TURN_ON_WIDTH=.01
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='competitive_sparse_code_state_ev_v2',seed=101,depth=8,width=128,atoms=512,
 activation='one_sided_cubic_identity_tail',turn_on_width=TURN_ON_WIDTH,
 updates=2,nonnegative=True,dictionary='shared_analysis_reconstruction_smooth_row_norm_epsilon_squared_1e-6',
 thresholds='1e-4+logaddexp(rho,0)',steps='.2*sigmoid(gamma)',initial_threshold=.1,initial_steps=[.1,.1],
 reconstruction_order='x-Dc1_then_analyze',synthesis='separate_native_biased_fc2',
 retained='full_noncompact_all8_LW_State_EV_rank32_query64_native_padded_BN',
 input_channels=[2,17,4,1],class_blocks=2,ffn_norms='native_LN128_LN512',
 initialization='fresh_native_seed101_fc1_weight_to_rawW_no_new_draws',auxiliary_loss=False,
 precision='sparse_code_amp_v2',checkpoint='pure_FFN_rng_preserved_native_State_chunks_unchanged')
COUNTS=dict(candidate=2327478,control=2327462)
TASK=dict(architecture='candidate',run_id='SPARSE_CODE_STATE_EV_LAYERWISE_RANGER',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
 workers=2,threads=4,cpus=12,memory_gib=128,batchnorm='native_single_gpu_padded_input_and_pair_BatchNorm',
 python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
MINUTES=dict(prepare=120,benchmark=135,summary=15,dispatch=30,complete=30,report=60)
SHUTDOWN_SECONDS=900
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],
 fixed_warmup=10,fixed_steps=40,validation_events=128000,validation_batch=512,
 inference_batch=256,inference_warmup=10,inference_steps=20,latency_warmup=10,latency_steps=100,
 checkpoint_interval=1000,heartbeat=100,max_seconds=MINUTES['benchmark']*60-SHUTDOWN_SECONDS,
 shutdown_margin=SHUTDOWN_SECONDS,
 max_skip_fraction=.05,memory_fraction=.9,host_memory_fraction=.9,margin=1.3,
 reserve_bytes=4*2**30,benchmark_bytes=8*2**30,source_bytes=256*2**20,max_resumes=8,
 single_training_allocation=True,allow_segmented=False,production_walltime='measured_single_allocation_no_arbitrary_cap')
PARITY=dict(math_rtol=1e-8,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
 active_rtol=2e-5,active_atol=2e-6,active_gradient_rtol=2e-4,active_gradient_atol=2e-5,
 amp_forward_rtol=.002,amp_forward_atol=.002,amp_gradient_rtol=.01,amp_gradient_atol=.001,
 restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
 loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5)
DATA_CONFIG_SHA256='ed1c4a48aad82ad39d5d853d3def55885088cc6b18d56074c301fe0be11c7f50'
# The contract table records the Windows CRLF checkout. Git stores the exact
# same text with LF; only these two explicit byte identities are authorized.
DATA_CONFIG_LF_SHA256='185454c9614a72b244b716f4f8281f14ec83226833ecea102484036805dcf7a0'
PROFILE_SCOPES={'code.analysis','code.reconstruction','code.feedback','code.synthesis',
 'code.ffn','code.native_attention','code.recompute','backward','optimizer'}
AMP_GRADIENT_POLICY=dict(version=SCIENCE['precision'],fp16_probe_loss_scale=256,forward_lengths=[1,2,3,7,17,65,97,128],
 forward_seeds=[2409,4291],gradient_cases=[[3,618],[7,1770],[128,4291]],
 gradient_unit='named_tensor_qkv_weight_slice_EV_State_head_and_step_scalar',forward_unit='ten_raw_logits_per_jet',
 state_clone='nonzero_State_output_Normal0_.02_private_seed_plus9000')
RESTART_PROBE_POLICY=dict(version='sparse_code_complete_bn_v1',learning_successes=16,
 tail_successes=12,maximum_attempts=64,split_successes=3,validation_after_successes=4)

def recipe():
    locked=dict(global_batch_size=512,epochs=50,steps_per_epoch=20000,total_steps=1000000,
      validation_events_per_epoch=1280000,validation_population=5000000,training_population=100000000,
      test_population=20000000,optimizer='Weaver_RAdam_plus_Lookahead',betas=[.95,.999],eps=1e-5,
      weight_decay=0.,lookahead_k=6,lookahead_alpha=.5,start_lr=.001,final_lr=1e-5,
      lr_decay_epochs=list(range(35,50)),gradient_clipping=None,
      precision='fp16_autocast_with_fp32_parameters_and_grad_scaler',
      checkpoint_selection='highest_validation_accuracy_first_tie',early_stopping=False,
      selected_relations=False,padding='official_Weaver_wrap_with_constant_mask',particle_limit=128,
      fetch_step=.01,stream='continuous_across_validation_epochs',weaver_version='0.4.17')
    if any(RECIPE.get(k)!=v for k,v in locked.items()):raise ValueError('Locked native recipe changed')
    row=deepcopy(RECIPE)
    row.update(pair_bias='eight_layerwise_native_bias_heads_shared_stem',workers_per_rank=2,
               ddp_batchnorm=PLATFORM['batchnorm'],evaluation_population=5000000,
               ddp_trimming='single_gpu_native_SequenceTrimmer',
               ddp_schedule_adaptation='single_gpu_batch512_attempt_clock')
    return row

def science_hash():
    return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
      parity=PARITY,policy=POLICY,amp_gradient_policy=AMP_GRADIENT_POLICY,
      restart_probe_policy=RESTART_PROBE_POLICY))

def production_bytes(parameters=COUNTS['candidate']):
    return 4*(8*parameters+2*2**20)+3*(24*parameters+16*2**20)+5000000*48+320*2**20

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']
