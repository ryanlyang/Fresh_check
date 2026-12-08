"""Independent covariance/matrix values, finite gradients and mechanism controls."""
from copy import deepcopy
import math
import numpy as np
import pytest
import torch
from part_ev_covariance import moments as M,matrix_root as NS,oracle as O,verification as V
from part_ev_covariance.head import features,CovarianceHead

torch.set_num_threads(1)
CPU=torch.device('cpu')


@pytest.mark.parametrize('n',[1,2,3,32,128])
@pytest.mark.parametrize('kind',V.KINDS)
def test_independent_scalar_covariance_boundaries_and_finite_gradients(n,kind):
    x,s,valid=V.view_fixture(n,kind,CPU);x.requires_grad_();s.requires_grad_()
    result=features(x,s,valid)
    ref=O.numpy_program(x[0].detach().numpy(),s[0].detach().numpy(),valid[0].numpy())
    for key,left in [('pi',result['moment']['pi']),('mu',result['moment']['mu']),
                     ('covariance',result['moment']['covariance']),('root',result['root']),('statistics',result['statistics'])]:
        torch.testing.assert_close(left[0],torch.as_tensor(ref[key]),atol=1e-10,rtol=1e-9)
    gradients=torch.autograd.grad(result['root'].square().sum()+result['statistics'].sum()+result['gate'].sum(),(x,s))
    assert all(g.isfinite().all() for g in gradients)
    assert (result['moment']['pi'][valid]>=.5/valid.sum()).all()
    assert not gradients[0][~valid].any() and not gradients[1][~valid].any()
    if kind=='constant' or n==1:
        assert not result['moment']['covariance'].any() and not result['gate'].any()


@pytest.mark.parametrize('diagonal',[False,True])
def test_independent_unsegmented_program_arbitrary_full_packet_gradients(diagonal):
    x,s,valid=V.view_fixture(7,'masked',CPU);x.requires_grad_();s.requires_grad_()
    left=features(x,s,valid,diagonal=diagonal);right=O.torch_core(x,s,valid,diagonal=diagonal)
    rp=torch.randn_like(left['root']);sp=torch.randn_like(left['statistics'])
    a=torch.autograd.grad((left['root']*rp).sum()+(left['statistics']*sp).sum()+left['gate'].sum(),(x,s))
    b=torch.autograd.grad((right['root']*rp).sum()+(right['statistics']*sp).sum()+right['gate'].sum(),(x,s))
    for l,r in zip(a,b):torch.testing.assert_close(l,r,atol=1e-8,rtol=1e-6)


def test_every_old_state_update_and_svec_frobenius_identity():
    x,s,mask=V.view_fixture(5,'ordinary',CPU);mom=M.compute(x,s,mask)
    result=NS.shrink_root(mom['covariance'],mom['neff']);history=NS.root(result['regularized'],history=True)
    ref=O.numpy_program(x[0].numpy(),s[0].numpy(),mask[0].numpy())
    assert len(history['stages'])==12
    for actual,expected in zip(history['stages'],ref['stages']):
        for a,b in zip(actual,expected):torch.testing.assert_close(a[0],torch.as_tensor(b),atol=1e-10,rtol=1e-9)
    head=CovarianceHead();a=torch.randn(32,32,dtype=torch.float64);a=(a+a.T)/2
    b=torch.randn_like(a);b=(b+b.T)/2;i,j=head.upper_indices
    torch.testing.assert_close(((a[i,j]*head.svec_scale)*(b[i,j]*head.svec_scale)).sum(),(a*b).sum())


@pytest.mark.parametrize('n',[3,65,127])
def test_nontrivial_constant_fp32_rows_center_exactly_under_nonuniform_masses(n):
    value=torch.linspace(-.9876543,.8765432,32,dtype=torch.float32)
    x=value[None,None].expand(1,n,32)
    raw=torch.linspace(-.8,.9,n,dtype=torch.float32)[None]
    data=features(x,raw,torch.ones(1,n,dtype=torch.bool))
    assert not data['moment']['covariance'].any() and not data['gate'].any()
    torch.testing.assert_close(data['moment']['mu'][0],value.double(),atol=0,rtol=0)


def test_ordinary_covariance_matches_separate_raw_moment_identity_as_reference_only():
    x,s,mask=V.view_fixture(128,'ordinary',CPU);result=features(x,s,mask);p=result['moment']['pi'][0]
    mu=(p[:,None]*x[0]).sum(0)
    raw=(x[0].T*p)@x[0]-mu[:,None]*mu[None,:]
    torch.testing.assert_close(result['moment']['covariance'][0],raw,atol=1e-10,rtol=1e-9)


def test_collision_sign_and_magnitude_control_cannot_leak_through_root_diagonal():
    proof=V.collision(CPU)
    assert proof['identical_statistics_error']==0 and proof['diagonal_packet_error']==0
    assert proof['sign_difference']>.1 and proof['magnitude_difference']>.01
    assert proof['full_logits'][0]!=proof['full_logits'][1]
    assert proof['diagonal_logits']==[0.,0.,0.] and proof['root_diagonal_leak']>1e-4


def test_uniform_startup_weight_floor_and_support_differentiation():
    x,s,mask=V.view_fixture(17,'ordinary',CPU);s=torch.zeros_like(s,requires_grad=True);x.requires_grad_()
    d=features(x,s,mask)
    torch.testing.assert_close(d['moment']['pi'],torch.full_like(s,1/17))
    torch.testing.assert_close(d['moment']['neff'],s.new_tensor([17.]))
    torch.testing.assert_close(d['alpha'],s.new_tensor([.05+.45*32/(32+17-1)]))
    extreme=features(x,torch.linspace(-1e30,1e30,17)[None],mask)
    assert extreme['moment']['pi'].min()>=.5/17 and extreme['moment']['neff']>1
    # Nonuniform bounded scores exercise shrinkage through effective support.
    score=torch.linspace(-.7,.7,17,dtype=torch.float64)[None].requires_grad_()
    result=features(x,score,mask)
    gradient=torch.autograd.grad(result['alpha'].sum(),score)[0]
    assert gradient.isfinite().all() and gradient.abs().max()>0


def test_mask_wrap_extension_permutation_and_conditional_gradients():
    x,s,mask=V.view_fixture(5,'ordinary',CPU);x.requires_grad_();s.requires_grad_()
    base=features(x,s,mask);order=torch.tensor([3,1,4,0,2]);permuted=features(x[:,order],s[:,order],mask[:,order])
    extra=123;indices=torch.arange(extra)%5
    padded=features(torch.cat((x,x[:,indices]),1),torch.cat((s,s[:,indices]),1),
                    torch.cat((mask,torch.zeros(1,extra,dtype=torch.bool)),1))
    for key in ('root','statistics','gate'):
        torch.testing.assert_close(base[key],permuted[key],atol=1e-10,rtol=1e-9)
        torch.testing.assert_close(base[key],padded[key],atol=1e-10,rtol=1e-9)
    torch.testing.assert_close(permuted['moment']['pi'],base['moment']['pi'][:,order])
    grad=torch.autograd.grad(padded['root'].sum()+padded['statistics'].sum(),(x,s))
    assert all(g.isfinite().all() for g in grad)


def test_basis_rotation_and_valid_replication_have_only_declared_invariances():
    x,s,mask=V.view_fixture(5,'ordinary',CPU);x=x*.1;s=s*0
    q=torch.linalg.qr(torch.randn(32,32,dtype=torch.float64))[0]
    a=features(x,s,mask);b=features(x@q,s,mask)
    torch.testing.assert_close(b['moment']['covariance'],q.T@a['moment']['covariance']@q,atol=1e-10,rtol=1e-9)
    torch.testing.assert_close(b['root'],q.T@a['root']@q,atol=1e-10,rtol=1e-9)
    replicated=features(x.repeat_interleave(2,1),s.repeat_interleave(2,1),mask.repeat_interleave(2,1))
    torch.testing.assert_close(a['moment']['covariance'],replicated['moment']['covariance'],atol=1e-10,rtol=1e-9)
    torch.testing.assert_close(replicated['moment']['neff'],2*a['moment']['neff'])
    assert not torch.equal(replicated['alpha'],a['alpha']) and not torch.equal(replicated['gate'],a['gate'])


@pytest.mark.parametrize('scale',[0.,1e-20,1e-7,.2])
def test_isotropic_repeated_eigenvalues_and_floor_dominated_roots_have_finite_gradients(scale):
    x,s,mask=V.isotropic_fixture(CPU,scale=scale);x.requires_grad_();s.requires_grad_()
    data=features(x,s,mask)
    accurate=O.converged(data['regularized'][0].detach().numpy())
    assert np.linalg.norm(data['root'][0].detach().numpy()-accurate)/np.linalg.norm(accurate)<1e-9
    gradient=torch.autograd.grad(data['root'].sum()+data['statistics'].sum(),(x,s))
    assert all(g.isfinite().all() for g in gradient)
    if scale==0:assert not data['gate'].any()


@pytest.mark.parametrize('fault',['nonfinite_x','nonfinite_score','unbounded','empty','too_many','wrong_channels','wrong_mask'])
def test_reject_invalid_domains_without_silent_fallback(fault):
    x,s,mask=V.view_fixture(3,'ordinary',CPU)
    if fault=='nonfinite_x':x[0,0,0]=float('inf')
    if fault=='nonfinite_score':s[0,0]=float('nan')
    if fault=='unbounded':x[0,0,0]=1.01
    if fault=='empty':mask[:]=False
    if fault=='too_many':x=x[:,:1].expand(1,129,32);s=s[:,:1].expand(1,129);mask=mask[:,:1].expand(1,129)
    if fault=='wrong_channels':x=x[:,:,:31]
    if fault=='wrong_mask':mask=mask.float()
    with pytest.raises((ValueError,FloatingPointError)):features(x,s,mask)


def test_production_never_calls_eigen_svd_or_inverse_and_rejects_bad_core(monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Production spectral/inverse shortcut')
    for name in ('eigh','eigvalsh','svd','inv'):monkeypatch.setattr(torch.linalg,name,forbidden)
    x,s,mask=V.view_fixture(7,'ordinary',CPU);data=features(x,s,mask)
    assert data['root_residual'].max()<1e-9
    with pytest.raises(FloatingPointError):NS.root(-torch.eye(32,dtype=torch.float64)[None])
    with pytest.raises(ValueError):NS.root(torch.eye(31,dtype=torch.float64)[None])
    with pytest.raises(ValueError):NS.root(torch.eye(32,dtype=torch.float32)[None])


def test_complete_remote_math_program_on_cpu_does_not_claim_gpu_evidence():
    row=V.math_checks(CPU)
    assert row['passed'] and len(row['cases'])==40 and row['maximum_gradient_tolerance_ratio']<=1
    assert row['converged_relative_error']<1e-9 and row['frechet_tolerance_ratio']<=1
