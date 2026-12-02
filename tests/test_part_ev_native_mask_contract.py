"""Production input guards must accept Weaver masks, not only toy bool masks."""
import importlib
import pytest
import torch


@pytest.fixture(params=['part_ev_depth_routing','part_ev_modes'])
def runtime(request):
    return importlib.import_module(request.param+'.runtime')


@pytest.mark.parametrize('dtype',[torch.bool,torch.float32,torch.float64,torch.int64,torch.uint8])
def test_finite_binary_native_masks_are_accepted_without_rewriting(runtime,dtype):
    values,_=runtime.tensors(runtime.fixed_batch(2,7),torch.device('cpu'))
    values[3]=values[3].to(dtype);values[3][0,0,-2:]=0
    saved=[v.clone() for v in values];pointers=[v.data_ptr() for v in values]
    runtime.input_health(values,torch.device('cpu'),1)
    assert pointers==[v.data_ptr() for v in values]
    for actual,before in zip(values,saved):
        assert actual.dtype==before.dtype and torch.equal(actual,before)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-float('inf'),.5,-1.,2.])
def test_numeric_masks_are_not_arbitrary_truthy_values(runtime,bad):
    values,_=runtime.tensors(runtime.fixed_batch(2,7),torch.device('cpu'))
    values[3]=values[3].float();values[3][0,0,0]=bad
    with pytest.raises(ValueError,match='Malformed/nonfinite/empty'):
        runtime.input_health(values,torch.device('cpu'),1)


@pytest.mark.parametrize('fault',['empty_event','empty_batch','channels','length','rank','complex',
                                 'feature_shape','nonfinite_padding','missing','extra'])
def test_binary_mask_admission_keeps_native_shape_empty_and_padding_guards(runtime,fault):
    values,_=runtime.tensors(runtime.fixed_batch(2,7),torch.device('cpu'));values[3]=values[3].float()
    if fault=='empty_event':values[3][0]=0
    elif fault=='empty_batch':values=[v[:0] for v in values]
    elif fault=='channels':values[3]=values[3].expand(-1,2,-1)
    elif fault=='length':values[3]=torch.ones(2,1,129)
    elif fault=='rank':values[3]=values[3][:,0]
    elif fault=='complex':values[3]=values[3].to(torch.complex64)
    elif fault=='feature_shape':values[1]=values[1][:,:16]
    elif fault=='nonfinite_padding':
        values[3][0,0,-1]=0;values[1][0,0,-1]=float('nan')
    elif fault=='missing':values.pop()
    else:values.append(torch.ones(1))
    with pytest.raises(ValueError,match='Malformed/nonfinite/empty'):
        runtime.input_health(values,torch.device('cpu'),1)


def test_actual_native_loader_float_mask_and_bool_mask_have_same_model_result(runtime):
    previous=torch.get_num_threads();torch.set_num_threads(2)
    try:
        base=runtime.build_model(trim=False).eval()
        values,_=runtime.tensors(runtime.fixed_batch(2,7),torch.device('cpu'))
        values[3][0,0,-2:]=False
        with torch.no_grad():expected=base(*values)
        values[3]=values[3].float();runtime.input_health(values,torch.device('cpu'),1)
        with torch.no_grad():actual=base(*values)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    finally:torch.set_num_threads(previous)
