"""Torch-free approved variant and disposable diagnostic boundaries."""
VERSION='reciprocal_observation_anchored_eta00625_v2'
ETA_INIT=.0625
FP16_PROBE_LOSS_SCALE=256
VARIANT=dict(version=VERSION,eta_init=ETA_INIT,t_raw_init='log(1/7)',kappa_init=.25,
    macros=3,steps_per_macro=2,width=128,rms_epsilon=1e-5,
    learned_precision='unchanged_v1_fp16_autocast',statistics_precision='unchanged_v1_fp32',
    fp16_probe_loss_scale=FP16_PROBE_LOSS_SCALE,
    training_recipe='unchanged_JetClass_Ranger_seed101_batch512_1M_attempts_50_checks_CE_only')
REQUEST_SCHEMA='reciprocal_eta00625_v2_diagnostic_request_v1'
REPORT_SCHEMA='reciprocal_eta00625_v2_diagnostic_report_v1'
RESOURCES=dict(partition='tier3',gpus=1,gpu='a100',cpus=4,memory_gib=16,minutes=45)
RAW_LIMIT=2*2**30
PACKET_LIMIT=128*2**20
SOURCE_LIMIT=256*2**20
