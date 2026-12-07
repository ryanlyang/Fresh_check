"""Torch-free frozen science, numerical policies and one-GH200 resources."""
from copy import deepcopy
from part_ev_fullscale.protocol import RECIPE,digest
from part_ev_state_compare.identity import identity_policy

SCHEMA='part_ev_shower_grammar_v1'
CLASSES=['QCD','Hbb','Hcc','Hgg','H4q','Hqql','Zqq','Wqq','Tbqq','Tbl']
SCIENCE=dict(version='tie_component_exact_latent_contraction_v1',seed=101,
    native='full_noncompact_all_eight_state_layerwise_rank32_query64',
    geometry='exclusive_angular_escheme_neartie_connected_components_v1',geometry_dtype='cpu_float64',
    eps_p=1e-6,tie_relative=2**-40,states=8,modes=8,rounds=16,event_chunk=1024,
    leaf_width=64,node_widths=[144,128,64],edge_widths=[136,64,64],
    physical_width=16,edge_physical_width=8,physical_readout_width=32,readout_width=778,
    fusion_width=128,norm_epsilon=1e-5,temperature=None,
    potentials='center1_tanh_U_center2_tanh_G_E_over_sqrt_arity',
    marginalization='latent_assignments_on_fixed_multiway_scaffold_not_topologies',
    elimination='physical_collapse_mode_rake_compress_reverse_logspace_exact_v1',
    grouping='power_of_two_zero_padding_pairwise_no_atomic_float_sum',
    mi='weighted_local_mutual_information_not_pooled_mi_no_logZ_input',
    initialization='isolated_cpu_xavier_all_linears_except_final_zero_v1',
    selected=False,compact=False,auxiliary_loss=False,head_checkpoint=False,
    overlap='pinned_copy_stream_one_future_two_host_slots_unique_device_metadata',
    precision='native_fp16_linears_fp32_inference_pooling_output_v1')
COUNTS=dict(control=2327462,grammar=2481678)
TASK=dict(architecture='grammar',run_id='LATENT_SHOWER_GRAMMAR_STATE_EV_LAYERWISE',seed=101,recipe='ranger_full_v1')
PLATFORM=dict(machine='aarch64',partition='tigris',gpu='gh200',gpus=1,local_batch=512,
    workers=2,threads=4,tree_workers=4,cpus=12,memory_gib=128,batchnorm='BatchNorm',
    python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python')
POLICY=dict(warmup=20,measured=4200,windows=[1000,1000,1000,1000,200],fixed_warmup=10,
    fixed_steps=40,validation_events=128000,validation_batch=512,inference_batch=256,
    inference_warmup=10,inference_steps=20,latency_warmup=10,latency_steps=100,
    checkpoint_interval=1000,heartbeat=100,max_seconds=18000,shutdown_margin=900,
    max_skip_fraction=.05,memory_fraction=.90,host_memory_fraction=.80,margin=1.30,
    reserve_bytes=4*2**30,benchmark_bytes=2*2**30,source_bytes=256*2**20,backend_bytes=128*2**20,
    max_train_hours=480,max_evaluate_hours=24,max_resumes=8)
PARITY=dict(math_rtol=1e-9,math_atol=1e-10,math_gradient_rtol=1e-7,math_gradient_atol=1e-9,
    posterior_rtol=2e-4,posterior_atol=2e-5,partition_absolute_per_variable=5e-6,
    posterior_consistency=3e-5,mi_slack=2e-5,forward_rtol=1e-5,forward_atol=1e-6,
    gradient_rtol=1e-4,gradient_atol=1e-5,active_rtol=3e-4,active_atol=1e-4,
    active_gradient_rtol=1e-3,active_gradient_atol=2e-4,amp_forward_rtol=2e-3,
    amp_forward_atol=2e-3,amp_gradient_rtol=1e-2,amp_gradient_atol=1e-3,
    restart_absolute=1e-4,restart_atol=1e-5,restart_rtol=1e-4,
    loss_absolute=2e-4,loss_atol=1e-4,loss_rtol=1e-5)
IDENTITY_POLICY=identity_policy(PARITY)
MINUTES=dict(prepare=120,benchmark=330,summary=15,dispatch=30,report=60)
BUILD_FLAGS=['-O3','-std=c++17','-fno-fast-math','-fno-associative-math','-ffp-contract=off','-pthread']
SENSITIVE={'feature_norm','membership_pool','node_norm','potentials','collapse','rake','compress',
    'offsets','reverse','reconstruction','posterior','mutual_information','summary','output','addition'}
PROFILE_SCOPES={'native_model_forward','grammar.geometry_d2h','grammar.wait_for_scaffold',
    'grammar.metadata_h2d','grammar.contextual_features','grammar.physical_collapse','grammar.rake',
    'grammar.compress','grammar.reverse','grammar.reconstruction','backward','optimizer',
    'grammar.membership_pools','grammar.potential_mlp','grammar.readout','grammar.cpu_clustering_descriptors','grammar.cpu_schedule'}

def recipe():
    row=deepcopy(RECIPE)
    row.update(pair_bias='layerwise',workers_per_rank=2,ddp_batchnorm='BatchNorm',
        evaluation_population=5000000,validation_stream='separate_continuous_single_gpu_stream',
        ddp_trimming='native_single_gpu_SequenceTrimmer',ddp_schedule_adaptation='single_gpu_no_ddp_full_batch',
        startup_rng='seed101_after_loader_iterators_restore_saved_after_raw_replay')
    return row

def science_hash():return digest(dict(science=SCIENCE,counts=COUNTS,task=TASK,recipe=recipe(),
    policy=POLICY,parity=PARITY,identity_policy=IDENTITY_POLICY,build_flags=BUILD_FLAGS,
    profile_scopes=sorted(PROFILE_SCOPES)))

def production_bytes(parameters=COUNTS['grammar']):
    return 4*(8*parameters+2**20)+3*(24*parameters+16*2**20)+5000000*48+320*2**20

def budget():return production_bytes()+POLICY['benchmark_bytes']+POLICY['source_bytes']+POLICY['backend_bytes']
