"""Torch-free declaration of a diagnostic, never production authority."""
SCHEMA = 'particle_field_gh200_precision_isolation_v1'
CASES = tuple((n, seed) for n in (1, 2, 3, 7, 17, 65, 97, 128) for seed in (618, 1770))
ORACLE_LENGTHS = (1, 2, 3, 7)
PROFILES = {
    'current_amp': (),
    'stem_fp32': ('embed1', 'embed2'),
    'classifier_fp32': ('classifier1', 'classifier2'),
    'stem_classifier_fp32': ('embed1', 'embed2', 'classifier1', 'classifier2'),
}
DECLARATION = dict(schema=SCHEMA, model_seed=101, batch=2, classes=10,
    cases=[dict(n=n, seed=s) for n, s in CASES], oracle_lengths=list(ORACLE_LENGTHS),
    profiles={k: list(v) for k, v in PROFILES.items()},
    scalar_linear_modules=77, parameters=2458763, parameter_tensors=227,
    forward_rtol=.002, forward_atol=.002, reference_rtol=2e-5, reference_atol=2e-6,
    comparison_units='each_jet_ten_raw_logits', centering=False, rescaling=False,
    profile_selection='none', native_fp16_reduced_precision_reduction=True,
    mode='eval_trim_false_checkpoint_false_grad_enabled_forward_only',
    note='FP32 selected maps also promote their following exact GELU; classifier outputs stay FP32.',
    authorizes_training=False, optimizer_updates=0, backward_calls=0, root_data_opened=False)
