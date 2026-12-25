"""User-approved native-skip restart authority for fresh two-A100 campaigns."""
VERSION='relational_compiled_sporc_native_skip_restart_v1'
PROFILE=dict(version=VERSION,successful_updates=12,max_attempts=64,
    split_after_successes=3,validation_after_successes=4,
    fixtures='native_relational_fixed_batch_10_seed3127_plus_length_7_8_9_by_attempt',
    trials=['uninterrupted','repeat','disk','resumed'],
    skip='exact_parameters_and_Ranger_native_scaler_backoff_forward_buffers_continue',
    state_bounds='unchanged_relational_restart_v1',health='every_attempt_original_raw_predicates',
    execution='first_attempt_exact_eager_precision_audit_then_required_compiled_backend',
    max_state_bytes=64*2**20,max_unique_states=49,max_state_total_bytes=2*2**30,
    max_transcript_bytes=64*2**20,max_checkpoint_bytes=128*2**20)
AUTHORITY={'probe':VERSION}
