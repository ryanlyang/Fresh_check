"""Immutable fresh-SPORC mass reference; no native computation changes."""
import hashlib
import json

VERSION='native_fp32_materialized_mass_finite_program_v1'
POLICY=dict(version=VERSION,format='native_structural_mass_witness_v1',
    arithmetic='exact_binary32_nearest_even_materialized_squares_all_three_term_reduction_orders',
    sum_orders=6,log_representable_steps=1,floor='native_binary32_1e-8',
    acceptance='union_of_log_enclosures_not_continuous_hull',
    additional_mass_envelope='unchanged_8eps_sum_squares_plus_2e-6_log',
    populations='dense_all_triangular_or_axial_exact_valid_only_packed',
    scope='fresh_four_candidate_SPORC_structural_proofs_only',
    unsupported='reject_overflow_nonfinite_FTZ_or_undeclared_fusion_no_allowance_expansion',
    primitive_accuracy_status='declared_empirical_log_enclosure_not_universal_library_guarantee',
    training_computation_changed=False)
NATIVE_SOURCES={
    'to_m2':'76eb202943b5a7f8069ce1385ee25e975de8c3efd4051f6b5bb99d7eaab3b309',
    'pairwise_lv_fts':'1f43582f45b7393d95eaed753d80909e43138544b2264a67179d613614fa1b6f'}


def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


POLICY_SHA256=digest(dict(policy=POLICY,native_sources=NATIVE_SOURCES))


def require_policy(version):
    if version!=VERSION or digest(dict(policy=POLICY,native_sources=NATIVE_SOURCES))!=POLICY_SHA256:
        raise ValueError('Exact approved structural mass policy required')
