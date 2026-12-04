"""The hypothesis head's intentional FP32 logit accumulation, not a dtype waiver."""

POLICY=dict(version='hypothesis_fp32_logit_identity_v1',candidate_dtype='torch.float32',
    native_fp32_dtype='torch.float32',native_amp_dtype='torch.float16',
    comparison_dtype='torch.float32',scope='initial_identity_logits_only',
    bounds='unchanged_PARITY',parameters_and_gradients='unchanged_strict_dtype')


def compare(actual,expected,*,method,amp,candidate_actual,candidate_expected,close):
    """Check each producer's contract before comparing values in FP32.

    Repeat comparisons are checked too. CPU fixtures do not enable CUDA AMP.
    All other methods keep the original strict comparison.
    """
    if method!='hypothesis':
        close(actual,expected,amp=amp)
        return None
    import torch
    native_dtype=torch.float16 if amp and actual.device.type=='cuda' else torch.float32
    return _values(actual,expected,native_dtype=native_dtype,amp=amp,
        candidate_actual=candidate_actual,candidate_expected=candidate_expected,close=close)


def _values(actual,expected,*,native_dtype,amp,candidate_actual,candidate_expected,close):
    import torch
    if actual.device!=expected.device or actual.shape!=expected.shape:
        raise ValueError('Hypothesis identity logit shape/device changed')
    for value,candidate in ((actual,candidate_actual),(expected,candidate_expected)):
        dtype=torch.float32 if candidate else native_dtype
        if value.dtype!=dtype or not torch.isfinite(value).all():
            raise ValueError('Hypothesis identity producer logit dtype/finite contract changed')
    close(actual.float(),expected.float(),amp=amp)
    return dict(policy=POLICY,actual_dtype=str(actual.dtype),expected_dtype=str(expected.dtype),
        candidate_actual=candidate_actual,candidate_expected=candidate_expected,
        comparison_dtype='torch.float32')


def validate(row,*,amp,pair):
    """CPU-light validation of the actual two-A100 comparison contract."""
    actual_candidate,expected_candidate=pair
    native='torch.float16' if amp else 'torch.float32'
    expected=dict(policy=POLICY,actual_dtype='torch.float32' if actual_candidate else native,
        expected_dtype='torch.float32' if expected_candidate else native,
        candidate_actual=actual_candidate,candidate_expected=expected_candidate,comparison_dtype='torch.float32')
    if row!=expected:raise ValueError('Missing/changed hypothesis logit dtype evidence')
