"""Torch-free approved variant and disposable diagnostic boundaries."""
VERSION='reciprocal_observation_anchored_eta00625_v2'
ETA_INIT=.0625
FP16_PROBE_LOSS_SCALE=256
VARIANT=dict(version=VERSION,eta_init=ETA_INIT,t_raw_init='log(1/7)',kappa_init=.25,
    macros=3,steps_per_macro=2,width=128,rms_epsilon=1e-5,
    learned_precision='unchanged_v1_fp16_autocast',statistics_precision='unchanged_v1_fp32',
    fp16_probe_loss_scale=FP16_PROBE_LOSS_SCALE,
    training_recipe='unchanged_JetClass_Ranger_seed101_batch512_1M_attempts_50_checks_CE_only')
CORE_QUALIFICATION_POLICY=dict(
    version='reciprocal_v2_core_autocast_scope_and_fixed_downscale_v1',
    approved_on='2026-12-21',scope='new_reciprocal_v2_qualification_only',
    predecessor='prospective_core_autocast_scope_and_fixed_downscale_v1',
    case_definition='original_Gaussian_X_scaled_only_core_seed_order_v1',
    cases=[[n,s,scale] for s in (2409,4291) for n in (1,2,3,7,17,65,97,128)
        for scale in (0.,1e-3,1e-2,1.,1e3)],
    loss_scale=2**-20,internal_scalar_backward='autocast_disabled_create_graph_true',
    outer_backward='outside_autocast_fixed_scale_then_exact_fp32_unscale',
    roles=['analytic_amp','scalar_amp','analytic_fp32'],
    leaves=['state','anchor','bias','P','T','t_raw','q_raw'],
    force_amp_fp32=dict(rtol=.002,atol=.002,unit='per_jet_L2'),
    scalar_force_output_outer=dict(rtol=.01,atol=.001,unit='whole_tensor_L2'),
    production_precision_and_scaler='unchanged',legacy_failures='retain_without_reclassification')
REQUEST_SCHEMA='reciprocal_eta00625_v2_diagnostic_request_v2'
REPORT_SCHEMA='reciprocal_eta00625_v2_diagnostic_report_v2'
RESOURCES=dict(partition='tier3',gpus=1,gpu='a100',cpus=4,memory_gib=16,minutes=45)
RAW_LIMIT=2*2**30
PACKET_LIMIT=128*2**20
SOURCE_LIMIT=256*2**20
