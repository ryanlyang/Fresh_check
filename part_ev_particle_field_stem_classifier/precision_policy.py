"""User-approved Tigris-only precision exception; no numerical-bound change."""
VERSION='particle_field_tigris_stem_classifier_fp32_v1'
PROFILE=dict(version=VERSION,platform='tigris',world_size=1,
    fp32_linear_modules=['embed1','embed2','classifier1','classifier2'],fp32_exact_gelu_after=['embed1','classifier1'],
    remaining_scalar_linears='original_FP16_autocast_73_maps',training_logits='raw_FP32_no_output_cast',
    masters='FP32',field_geometry_reductions='unchanged',evaluation='unchanged_FP32',
    fp64_reference_mode='preserved',backend='native_FP16_reduction_True_TF32_False',
    numerical_bounds='unchanged_v3_per_jet_forward_v2_per_tensor_gradients',
    prospective_input_seeds=[12409,19081],model_seed=101,
    disclosure='explicit_precision_variant_not_the_original_all_scalar_FP16_comparison')
