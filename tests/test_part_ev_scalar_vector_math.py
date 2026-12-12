import pytest
import torch
from part_ev_scalar_vector import verification as V,fixtures,oracle
from part_ev_scalar_vector.geometry import dot,norm2,condition
from part_ev_scalar_vector.norm import scalar_norm,vector_norm
from part_ev_scalar_vector.attention import VectorLinear,dropout
from part_ev_scalar_vector.model import ScalarVectorTransformer

torch.set_num_threads(2)

@pytest.mark.parametrize('n',[1,2,17,65,97,128])
@pytest.mark.parametrize('kind',V.KINDS)
def test_independent_component_reference_and_all_derivatives(n,kind):
    row=V._reference_case(n,kind)
    assert len(row['gradients'])==57

def test_formal_joint_transform_not_physical_detector_invariance():
    row=V.transformation_checks()
    assert len(row['cases'])==5 and row['fixed_reference_boost_difference']>1e-5

def test_gradcheck_and_multistep_directional_checks():
    assert len(V.numerical_derivatives()['directional'])==3

def test_mask_permutation_batch_and_zero_padding_gradient():
    assert V.set_checks()['masked_gradient_zero']

def test_signs_component_mixing_and_shared_dropout():
    a=torch.tensor([[5.,3.,4.,0.],[0.,1.,2.,3.]],dtype=torch.float64)
    u=a.new_tensor([1,0,0,0])
    assert torch.equal(dot(a,a),a.new_tensor([0,-14]))
    assert torch.equal(norm2(a,u),a.square().sum(-1))
    assert torch.equal(norm2(a,u,lab=False),norm2(a,u))
    linear=VectorLinear(2,3).double()
    v=torch.arange(8,dtype=torch.float64).reshape(1,2,4)
    assert torch.allclose(linear(v),torch.stack([linear.weight@v[...,i].T for i in range(4)],-1).transpose(0,1))
    x=torch.ones(2,3,4);torch.manual_seed(19)
    result=dropout(x,.5,True,vector=True)
    assert torch.equal(result,result[...,:1].expand_as(result))

def test_cancellation_against_same_rounded_fp32_operands():
    a=torch.tensor([[1e8,1e8,1.,-1.]],dtype=torch.float32)
    b=torch.tensor([[1e8,1e8,-1.,1.]],dtype=torch.float32)
    actual=dot(a,b).double();reference=oracle.minkowski(a.double(),b.double())
    scale=(a.double()*b.double()).abs().sum(-1)
    assert torch.all((actual-reference).abs()<=8*torch.finfo(torch.float32).eps*scale)

def test_independent_block_intermediates_and_explicit_dropout_masks():
    model=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=False,checkpointed=False).double().train()
    x,p,m=fixtures.core(2,3);masks=fixtures.masks(2,4,8,2,2,2)
    actual=model.forward_core(x,p,m,masks=masks,return_states=True)
    params=dict(model.named_parameters())
    reference,stages=oracle.forward(x,p,m,params,heads=2,depth=2,masks=masks,return_states=True)
    torch.testing.assert_close(actual[0],reference,rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(actual[1],stages[-1][0],rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(actual[2],stages[-1][1],rtol=1e-8,atol=1e-10)

def test_extreme_conditioning_preserves_scale_and_valid_mask():
    x,p,m=fixtures.core(2,7);p=p*1e30;u=p.new_tensor([1,0,0,0])
    q,mean,loga=condition(p,m,u)
    assert torch.all((q.square().sum(-1).sum(-1)/m.sum(-1))<1+1e-12)
    torch.testing.assert_close(q*loga.exp()[:,None,None]*20,torch.where(m[...,None],p,0),rtol=1e-12,atol=1e-10)

@pytest.mark.parametrize('kind',['empty','nan','inf'])
def test_bad_core_inputs_fail_without_repair(kind):
    model=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=1,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(1,2)
    if kind=='empty':m.zero_()
    else:p[0,0,0]=float(kind)
    with pytest.raises((ValueError,FloatingPointError)):model.forward_core(x,p,m)
