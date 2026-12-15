"""Single-GH200 authority ported from the approved bounded native-skip revision."""
VERSION='scalar_vector_tigris_native_skip_restart_v1'
PROFILE=dict(version=VERSION,successful_updates=12,max_attempts=64,
    split_after_successes=3,validation_after_successes=4,
    fixtures='fixed_batch_10_seed719101_lengths_7_8_9_by_attempt',
    trials=['uninterrupted','repeat','disk','resumed'],skip='exact_model_and_Ranger_native_scaler_backoff',
    state_bounds='unchanged_scalar_vector_restart_v1',max_state_bytes=64*2**20,
    max_unique_states=49,max_state_total_bytes=2*2**30,max_transcript_bytes=64*2**20,
    max_checkpoint_bytes=128*2**20)
AUTHORITY={'probe':VERSION}
