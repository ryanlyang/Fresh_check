"""Native/grammar logit dtype regression; no global dtype/tolerance waiver."""
import pytest
import torch
from part_ev_shower_grammar import verification as V
from part_ev_shower_grammar.config import PARITY


@pytest.mark.parametrize('control_dtype',[torch.float16,torch.float32])
def test_identity_compares_declared_output_types_in_fp32_without_rounding_candidate(control_dtype):
    control=torch.tensor([[1.,-2.,0.]],dtype=control_dtype)
    candidate=control.float().clone();candidate[0,0]+=0.00025
    saved_control=control.clone();saved_candidate=candidate.clone()
    result=V.compare_identity_outputs(candidate,control,control_dtype=control_dtype,
        rtol=PARITY['amp_forward_rtol'],atol=PARITY['amp_forward_atol'])
    assert result['output_dtypes']==dict(control=str(control_dtype),grammar='torch.float32',comparison='torch.float32')
    expected=V.compare_tensor(candidate,control.float(),PARITY['amp_forward_rtol'],PARITY['amp_forward_atol'])
    assert result['output_ratio']==expected and 0<expected<1
    assert torch.equal(control,saved_control) and torch.equal(candidate,saved_candidate)
    assert control.dtype==control_dtype and candidate.dtype==torch.float32


@pytest.mark.parametrize('candidate_dtype,actual_control_dtype,expected_control_dtype',[
    (torch.float16,torch.float16,torch.float16),
    (torch.float64,torch.float16,torch.float16),
    (torch.float32,torch.float32,torch.float16),
    (torch.float32,torch.float16,torch.float32),
    (torch.float32,torch.float64,torch.float32),
    (torch.float32,torch.float32,torch.float64),
])
def test_unexpected_output_dtype_is_rejected_before_comparison(candidate_dtype,actual_control_dtype,expected_control_dtype):
    with pytest.raises(ValueError,match='output dtype'):
        V.compare_identity_outputs(torch.ones(2,10,dtype=candidate_dtype),torch.ones(2,10,dtype=actual_control_dtype),
            control_dtype=expected_control_dtype,rtol=PARITY['amp_forward_rtol'],atol=PARITY['amp_forward_atol'])


@pytest.mark.parametrize('control_dtype,rtol,atol',[
    (torch.float16,PARITY['amp_forward_rtol'],PARITY['amp_forward_atol']),
    (torch.float32,PARITY['forward_rtol'],PARITY['forward_atol']),
])
def test_original_numeric_bounds_still_reject_disagreement(control_dtype,rtol,atol):
    control=torch.zeros(2,10,dtype=control_dtype)
    candidate=control.float().clone();candidate[0,0]=2*atol
    with pytest.raises(AssertionError):
        V.compare_identity_outputs(candidate,control,control_dtype=control_dtype,rtol=rtol,atol=atol)


@pytest.mark.parametrize('which',['control','grammar'])
@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_nonfinite_outputs_are_rejected(which,value):
    control=torch.zeros(2,10,dtype=torch.float16);candidate=control.float()
    (control if which=='control' else candidate)[0,0]=value
    with pytest.raises(ValueError,match='Nonfinite identity output'):
        V.compare_identity_outputs(candidate,control,control_dtype=torch.float16,
            rtol=PARITY['amp_forward_rtol'],atol=PARITY['amp_forward_atol'])


def test_shape_mismatch_and_other_probe_dtype_mismatches_remain_strict():
    with pytest.raises(AssertionError):
        V.compare_identity_outputs(torch.zeros(1,10),torch.zeros(2,10,dtype=torch.float16),
            control_dtype=torch.float16,rtol=PARITY['amp_forward_rtol'],atol=PARITY['amp_forward_atol'])
    with pytest.raises(AssertionError,match='dtype'):
        V.compare_tensor(torch.zeros(2,10),torch.zeros(2,10,dtype=torch.float16))


@pytest.mark.parametrize('amp',[False,True])
def test_complete_identity_probe_records_actual_cpu_output_contract(amp):
    from part_ev_shower_grammar.backend import ACTIVE_BACKEND,OracleBackend
    torch.set_num_threads(2);token=ACTIVE_BACKEND.set(OracleBackend())
    try:result=V.identity(torch.device('cpu'),amp=amp)
    finally:ACTIVE_BACKEND.reset(token)
    # CPU disables native AMP even when requested; never claim CUDA execution.
    assert result['passed'] and result['amp']==amp
    assert result['output_dtypes']==dict(control='torch.float32',grammar='torch.float32',comparison='torch.float32')
    assert result['initial_exact'] and result['native_rng_exact'] and result['native_state_active']
    assert 0<=result['output_ratio']<=1 and 0<=result['gradient_ratio']<=1
    assert result['shared_gradient_tensors']>0 and result['post_forward_state']


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual CUDA identity requires a GPU')
def test_complete_cuda_amp_identity_uses_fp16_native_and_fp32_grammar_logits():
    from part_ev_shower_grammar.backend import ACTIVE_BACKEND,OracleBackend
    token=ACTIVE_BACKEND.set(OracleBackend())
    try:result=V.identity(torch.device('cuda'),amp=True)
    finally:ACTIVE_BACKEND.reset(token)
    assert result['passed'] and result['amp'] is True
    assert result['output_dtypes']==dict(control='torch.float16',grammar='torch.float32',comparison='torch.float32')
    assert 0<=result['output_ratio']<=1 and 0<=result['gradient_ratio']<=1
