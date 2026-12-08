"""Torch-free execution policy; scientific model/recipe and 90% gate unchanged."""
POLICY=dict(schema='sporc_phase_memory_v1',gpu_fraction=.90,
    cleanup='zero_completed_gradients_gc_empty_unused_cache_at_phase_boundaries',
    phase_peak_resets=False,whole_arm_peaks='monotonic_since_single_arm_start_reset',
    validation='same_entry_exit_cleanup_in_benchmark_and_production',
    inference='cleanup_between_distinct_fixed_batch_cases',
    evaluation='cleanup_at_finite_file_boundaries_not_every_batch')


def arm_phases(method,arm):
    names=['training']+(['checkpoint_io'] if arm=='candidate' else [])+['validation','stress']
    if arm=='candidate' and method in ('grammar','frames'):
        kinds=('tie','comb','mixed') if method=='grammar' else ('highboost','transition','collinear_low','mixed')
        for kind in kinds:names.extend(['pathological.'+kind+'.train','pathological.'+kind+'.validation'])
    return names+['inference']+(['finite_file'] if arm=='candidate' else [])
