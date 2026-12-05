"""Explicit hypothesis/decay FP32 logit accumulation, not a dtype waiver."""

POLICY=dict(version='hypothesis_fp32_logit_identity_v1',candidate_dtype='torch.float32',
    native_fp32_dtype='torch.float32',native_amp_dtype='torch.float16',
    comparison_dtype='torch.float32',scope='initial_identity_logits_only',
    bounds='unchanged_PARITY',parameters_and_gradients='unchanged_strict_dtype')
DECAY_POLICY=dict(POLICY,version='decay_fp32_logit_identity_v1')


def policy_for(method):
    if method=='hypothesis':return POLICY
    if method=='decay':return DECAY_POLICY
    raise ValueError('No FP32 logit identity exception for this method')


def compare(actual,expected,*,method,amp,candidate_actual,candidate_expected,close):
    """Check each producer's contract before comparing values in FP32.

    Repeat comparisons are checked too. CPU fixtures do not enable CUDA AMP.
    All other methods keep the original strict comparison.
    """
    if method not in ('hypothesis','decay'):
        close(actual,expected,amp=amp)
        return None
    import torch
    native_dtype=torch.float16 if amp and actual.device.type=='cuda' else torch.float32
    return _values(actual,expected,native_dtype=native_dtype,amp=amp,method=method,
        candidate_actual=candidate_actual,candidate_expected=candidate_expected,close=close)


def _values(actual,expected,*,native_dtype,amp,candidate_actual,candidate_expected,close,method='hypothesis'):
    import torch
    policy=policy_for(method)
    if actual.device!=expected.device or actual.shape!=expected.shape:
        raise ValueError(method.capitalize()+' identity logit shape/device changed')
    for value,candidate in ((actual,candidate_actual),(expected,candidate_expected)):
        dtype=torch.float32 if candidate else native_dtype
        if value.dtype!=dtype or not torch.isfinite(value).all():
            raise ValueError(method.capitalize()+' identity producer logit dtype/finite contract changed')
    close(actual.float(),expected.float(),amp=amp)
    return dict(policy=policy,actual_dtype=str(actual.dtype),expected_dtype=str(expected.dtype),
        candidate_actual=candidate_actual,candidate_expected=candidate_expected,
        comparison_dtype='torch.float32')


def validate(row,*,amp,pair,method='hypothesis'):
    """CPU-light validation of the actual two-A100 comparison contract."""
    actual_candidate,expected_candidate=pair
    native='torch.float16' if amp else 'torch.float32'
    expected=dict(policy=policy_for(method),actual_dtype='torch.float32' if actual_candidate else native,
        expected_dtype='torch.float32' if expected_candidate else native,
        candidate_actual=actual_candidate,candidate_expected=expected_candidate,comparison_dtype='torch.float32')
    if row!=expected:raise ValueError('Missing/changed '+method+' logit dtype evidence')
