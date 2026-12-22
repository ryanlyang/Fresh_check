"""Versioned qualification policy; no model/training/optimizer changes."""
import hashlib
import json

VERSION='native_fp32_coordinate_qualification_and_replay_v1'
POLICY=dict(version=VERSION,format='native_pair_coordinate_witness_v1',
    sqrt_representable_steps=1,division_representable_steps=2,
    log_representable_steps=1,atan2_representable_steps=3,
    arithmetic='exact_nearest_even_binary32_separate_or_square_add_fusion',
    subnormals='gradual_rounding_required_no_FTZ_exception',
    coordinate_zero_and_axis_cases='exact_native_signed_axis_conventions',
    atan_reference='rational_alternating_series_Machin_pi_relative_remainder_2^-180',
    sqrt_log_reference='outward_Decimal90_then_exact_rational_binary32_rounding',
    final_rtol=2e-5,final_atol=2e-6,mass_envelope='unchanged_8eps_sum_squares_plus_2e-6_log',
    primitive_accuracy_status='declared_empirical_qualification_envelopes_not_universal_library_guarantees',
    fresh_rank_geometry_bank='all_3_gradient_16_forward_8_controls_exact_inputs_and_order',
    training_computation_changed=False)
NATIVE_SOURCES={
 'delta_phi':'8da6af162c63825608870e6cee8e88d14b81c1418daed4b52e8147d74e7b3a83',
 'delta_r2':'ff49ca49aa102d6486b072876b67733ac8a4a1c0fc7114d6c08b9b70126063c6',
 'to_pt2':'fabd4ec089ce4f120a037aca21e094e58d0d85267bd3e4d86e731082b3ed3cac',
 'to_ptrapphim':'ecdc1a6246a693e73271f61af6915a88021027e6406e178a88e76212dcf659fa',
 'pairwise_lv_fts':'1f43582f45b7393d95eaed753d80909e43138544b2264a67179d613614fa1b6f'}

def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

POLICY_SHA256=digest(dict(policy=POLICY,native_sources=NATIVE_SOURCES))

def require_policy(version):
    if version!=VERSION or digest(dict(policy=POLICY,native_sources=NATIVE_SOURCES))!=POLICY_SHA256:
        raise ValueError('Exact native geometry qualification policy required')

def proof_binding(spec,job_id,rank,gpu,source_package):
    return dict(source_sha256=spec['source_sha256'],science_sha256=spec['science_sha256'],
        job_id=job_id,rank=rank,world_size=2,gpu=gpu,source_package=source_package)
