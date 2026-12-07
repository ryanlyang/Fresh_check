"""Declared geometric inductive bias; physical provenance is not certification.

Submission checks the fixed contract. Preparation additionally checks native
inputs and independent CPU oracles. GPU admission remains a separate decision.
No external certificate, historical tag or user-authored pass flag is accepted.
"""
from copy import deepcopy
from pathlib import Path
from part_ev_fullscale.protocol import file_sha256, digest
from .config import SCIENCE
from .public_audit import run as public_source_audit
from .public_source_contract import ARTIFACTS

PROFILE = 'declared_perigee_compatibility_v1'
UNKNOWN = (
    'Historical Delphes observation definition used for this JetClass-I release',
    'Exact correspondence of stored direction/reference to the declared perigee map',
    'Actual dataset error from using particle-flow-rescaled pT as a curvature proxy',
    'Historical producer-chain execution; supplied references are source-derived arithmetic',
)
CONTRACT = dict(version='declared_measurement_contract_v2',observation_model=PROFILE,
    historical_delphes_tag=None,dataset_geometry_certified=False,
    physical_provenance_unknowns=list(UNKNOWN),
    assumptions=dict(length_unit='mm',tanh_scale_mm=1.,field_tesla=3.8,reference=[0.,0.,0.],
        direction='stored_px_py_pz_as_tangent_proxy',curvature='stored_pt_proxy',
        observation_map='section_5_signed_normal_curvature_aware',
        errors='clipped_native_marginals_as_robust_scale_not_calibrated_covariance'),
    claim='classification_with_declared_geometric_inductive_bias_not_vertex_reconstruction',
    input_policy='native_tensors_only_no_raw_recovery_no_new_supervision',
    admission_policy=SCIENCE['measurement_admission'])
CONTRACT_SHA256 = digest(CONTRACT)
SOURCES = [dict(url=r['url'],commit=r['commit'],sha256=r['sha256']) for r in ARTIFACTS]+[
    dict(url='https://arxiv.org/abs/2202.03772',
         fact='Paper documents millimetres and tracking errors, not the exact producer revision.')]


class ScientificAuditBlocked(ValueError):
    """A required input/declared-model check failed, not missing provenance."""


def report():
    """Torch-free, dataset-free contract inspection. Not a prepared audit pass."""
    root=Path(__file__).resolve().parents[1]
    paths=('particle_transformer/data/JetClass/JetClass_full.yaml',
           'part_ev_fullscale/data.py','part_ev_fullscale/model.py')
    public=public_source_audit()
    return dict(schema='common_origin_measurement_audit_v2',passed=False,complete=False,
        submission_contract_ready=True,status='declared_contract_ready_preparation_pending',
        authorizes_training=False,declared_contract_passed=public['public_source_checks_passed'],
        input_contract_passed=None,declared_model_oracles_passed=None,
        observation_model=PROFILE,contract=deepcopy(CONTRACT),contract_sha256=CONTRACT_SHA256,
        historical_delphes_tag=None,dataset_geometry_certified=False,
        physical_provenance_unknowns=list(UNKNOWN),sources=deepcopy(SOURCES),public_source_audit=public,
        native_inputs=dict(features=17,vectors=['px','py','pz','energy'],charge_channel=5,
            processed_ip_channels=[11,13],clipped_error_channels=[12,14],
            padding='wrapped native features/vectors; constant validity mask',
            local_source_sha256={p:file_sha256(root/p) for p in paths}),
        pending_required_evidence=['bounded_native_train_input_quality','independent_cpu_model_oracles',
                                   'complete_remote_GH200_benchmark'],
        note='Unknown historical producer is nonblocking. This inspection alone does not admit production.')


def require_contract(expected=None):
    row=report()
    if (SCIENCE['geometry_profile']!=PROFILE or expected not in (None,CONTRACT_SHA256)
            or not row['declared_contract_passed']):
        raise ScientificAuditBlocked('Declared observation-model contract changed or source checks failed')
    return row


def validate_cpu_math(row):
    import math
    expected={(n,k) for n in (1,2,3,7) for k in
              ('ordinary','parallel','saturated','missing','neutral','masked')}
    if (row.get('passed') is not True or len(row.get('cases',[]))!=len(expected)
            or {(r['n'],r['kind']) for r in row['cases']}!=expected
            or any(r.get('finite_gradient') is not True for r in row['cases'])
            or any(row.get(k) is not True for k in ('conditional_not_producer_certification',
                'independent_helix_roots','analytic_jacobians','finite_program_gradients',
                'explicit_row_deletion','gradcheck','nonlinear_reference'))):
        raise ScientificAuditBlocked('Incomplete independent CPU declared-model oracles')
    for key,limit in (('maximum_geometry_error',1e-9),('maximum_gradient_error',1e-6)):
        value=row.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=limit:
            raise ScientificAuditBlocked('CPU declared-model oracle value/gradient bound failed')


def prepared(quality,cpu_math,inventory,data_contents,data_config_sha256):
    from .quality import validate as validate_quality
    row=require_contract()
    validate_quality(quality,inventory,data_contents,data_config_sha256)
    validate_cpu_math(cpu_math)
    row.update(passed=True,complete=True,input_contract_passed=True,declared_model_oracles_passed=True,
        status='prepared_input_and_model_checks_passed_remote_benchmark_pending',
        input_quality=deepcopy(quality),cpu_math_sha256=digest(cpu_math),
        pending_required_evidence=['complete_remote_GH200_benchmark'])
    return row


def validate_prepared(row,spec):
    """Recompute pass/fail and the complete record; do not trust saved booleans."""
    try:
        expected=prepared(row['input_quality'],spec['cpu_math'],spec['inventory'],
                          spec['data_contents'],spec['data_config_sha256'])
    except (KeyError,TypeError) as exc:
        raise ScientificAuditBlocked('Missing required prepared input/model audit evidence') from exc
    if row!=expected:
        raise ScientificAuditBlocked('Prepared input/model audit changed, missing or incompatible')
    return row
