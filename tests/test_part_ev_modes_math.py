import copy
import math
import pytest
import torch
from part_ev_modes.head import MultiModeHead,direction,score
from part_ev_modes import oracles,verification as V

@pytest.fixture(autouse=True)
def threads():
    n=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)

def test_independent_scalar_oracle_and_all_input_parameter_gradients():
    assert V.oracle(torch.device('cpu'))['responsibility_gradients']

@pytest.mark.parametrize('magnitude',[0.,1e-35,1e-8,1e-6,2e-6,1.,1e20,1e38])
def test_guard_zero_extreme_range_finite_forward_backward(magnitude):
    x=(torch.arange(1,129).float()/128*magnitude).requires_grad_()
    actual,guard,radius=direction(x)
    expected=x.double()/torch.linalg.vector_norm(x.double()).clamp_min(1e-6)
    torch.testing.assert_close(actual.double(),expected,rtol=2e-6,atol=1e-7)
    (actual*torch.linspace(-1,1,128)).sum().backward()
    assert x.grad.isfinite().all() and actual.isfinite().all() and radius.isfinite().all()
    if magnitude==0:torch.testing.assert_close(x.grad,torch.linspace(-1,1,128)*1e6)

def test_fp64_gradcheck_normal_small_zero_and_scale_extremes():
    for magnitude in (0.,1e-8,1.):
        x=(torch.randn(2,5,dtype=torch.float64)*magnitude).requires_grad_()
        assert torch.autograd.gradcheck(lambda t:direction(t)[0],(x,),eps=1e-10 if magnitude<1e-6 else 1e-6,
            atol=1e-4,rtol=1e-5)
    head=MultiModeHead().double();z=torch.randn(1,128,dtype=torch.float64,requires_grad=True)
    for raw in (-1e6,1e6):
        with torch.no_grad():head.raw_scale.fill_(raw)
        loss=head(z).square().mean();grads=torch.autograd.grad(loss,(z,*head.parameters()),retain_graph=True)
        assert all(g.isfinite().all() for g in grads)

def test_mode_and_class_permutations_orthogonal_coordinates_batch_rows_and_bounds():
    head=MultiModeHead().double();z=torch.randn(3,128,dtype=torch.float64)
    p,b,a=head.prototypes,head.class_bias,head.raw_scale;actual=score(z,p,b,a)
    mode=torch.tensor([2,0,3,1]);classes=torch.tensor([2,1,9,4,0,5,3,6,8,7])
    torch.testing.assert_close(score(z,p[:,mode],b,a),actual,rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(score(z,p[classes],b[classes],a),actual[:,classes],rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(score(z[:1],p,b,a),actual[:1],rtol=1e-9,atol=1e-10)
    q,_=torch.linalg.qr(torch.randn(128,128,dtype=torch.float64))
    torch.testing.assert_close(score(z@q,p@q,b,a),actual,rtol=1e-9,atol=1e-10)
    s=(1+63*a.sigmoid())*torch.einsum('bd,ckd->bck',direction(z)[0],direction(p)[0])
    assert ((actual-b)>=s.max(-1).values-math.log(4)-1e-12).all()
    assert ((actual-b)<=s.max(-1).values+1e-12).all()
    assert not torch.allclose(s.mean(-1)+b,actual)
    assert not torch.allclose(s.max(-1).values+b,actual)

def test_duplicate_logits_and_summed_copy_gradients_joint_distribution():
    head=MultiModeHead().double();z=torch.randn(2,128,dtype=torch.float64)
    p=head.prototypes.detach().clone().requires_grad_();d=p.detach().repeat_interleave(2,1).requires_grad_()
    logits=score(z,p,head.class_bias,head.raw_scale);duplicate=score(z,d,head.class_bias,head.raw_scale)
    torch.testing.assert_close(logits,duplicate,rtol=1e-9,atol=1e-10)
    labels=torch.tensor([2,7]);f=torch.nn.functional.cross_entropy
    gp=torch.autograd.grad(f(logits,labels),p)[0];gd=torch.autograd.grad(f(duplicate,labels),d)[0]
    torch.testing.assert_close(gp,gd.reshape(10,4,2,128).sum(2),rtol=1e-9,atol=1e-10)
    s=(1+63*head.raw_scale.sigmoid())*torch.einsum('bd,ckd->bck',direction(z)[0],direction(p)[0])
    joint=(s+head.class_bias[None,:,None]-math.log(4)).flatten(1).softmax(-1).reshape(2,10,4).sum(-1)
    torch.testing.assert_close(joint,logits.softmax(-1),rtol=1e-9,atol=1e-10)

def test_positive_scale_invariance_tangential_gradients_and_guard_exception():
    head=MultiModeHead().double();z=torch.randn(2,128,dtype=torch.float64,requires_grad=True)
    actual=head(z);torch.testing.assert_close(score(z*7,head.prototypes*3,head.class_bias,head.raw_scale),actual)
    gz,gp=torch.autograd.grad(actual.square().mean(),(z,head.prototypes))
    torch.testing.assert_close((gz*z).sum(-1),torch.zeros(2,dtype=z.dtype),atol=1e-10,rtol=0)
    torch.testing.assert_close((gp*head.prototypes).sum(-1),torch.zeros(10,4,dtype=z.dtype),atol=1e-10,rtol=0)
    x=torch.ones(1,128,dtype=z.dtype)*1e-10
    assert not torch.equal(direction(x)[0],direction(x*2)[0])

def test_zero_features_bias_only_and_invalid_prototypes_are_not_silently_repaired():
    head=MultiModeHead();z=torch.zeros(2,128,requires_grad=True)
    with torch.no_grad():head.class_bias.copy_(torch.arange(10)/10)
    torch.testing.assert_close(head(z),head.class_bias.expand(2,10),rtol=0,atol=0)
    head(z).sum().backward();assert z.grad.isfinite().all()
    with torch.no_grad():head.prototypes[1,2].zero_()
    assert not head.healthy() and not head(z).isfinite().all()
    assert head.prototypes[1,2].count_nonzero()==0

def test_k1_takes_same_qr_first_direction_and_bounded_shared_scale():
    head=MultiModeHead();single=MultiModeHead(modes=1)
    assert torch.equal(single.prototypes,head.prototypes[:,:1])
    assert (1+63*head.raw_scale.sigmoid()).item()==pytest.approx(16.)
    assert sum(p.numel() for p in head.parameters())==5131
    assert sum(p.numel() for p in single.parameters())==1291

def test_cpu_autocast_cannot_turn_hidden_head_gemm_into_half():
    from part_ev_modes.precision import OBSERVATIONS,SENSITIVE
    head=MultiModeHead();row={'sensitive':{}};token=OBSERVATIONS.set(row)
    try:
        with torch.autocast('cpu',dtype=torch.bfloat16):out=head(torch.randn(2,128,dtype=torch.bfloat16))
    finally:OBSERVATIONS.reset(token)
    assert out.dtype==torch.float32
    assert row['sensitive']=={n:{'torch.float32'} for n in SENSITIVE}
