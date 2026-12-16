"""Inherited substantive baseline checks, applied to the independent stem variant."""
"""Independent values/intermediates, dense kernels and attached derivatives."""
import math
import pytest
import torch
from part_ev_particle_field_stem_classifier import oracle as O,fixtures
from part_ev_particle_field_stem_classifier.basis import basis
from part_ev_particle_field_stem_classifier.geometry import geometry
from part_ev_particle_field_stem_classifier.measures import measures
from part_ev_particle_field_stem_classifier.field import Field,local_contrast
from part_ev_particle_field_stem_classifier.model import ParticleFieldTransformer,build_model,inventory

torch.set_num_threads(1)

def assert_close(a,b,*,grad=False):
    torch.testing.assert_close(a,b,rtol=1e-7 if grad else 1e-8,atol=1e-9 if grad else 1e-10)

def test_actual_inventory_and_nonzero_initialization():
    m=build_model();assert sum(p.numel() for p in m.parameters())==2458763 and len(inventory(m))==227
    assert sum(p.numel() for p in m.blocks[0].parameters())==200352
    assert len(m.blocks)==12 and not hasattr(m,'mod')
    assert all(bool(b.field.theta_R.count_nonzero()) and bool(b.field.theta_I.count_nonzero()) for b in m.blocks)

@pytest.mark.parametrize('n',[1,2,17,65,97,128])
def test_basis_full_modes_polynomials_seams_and_eta_tails(n):
    x,p,mask=fixtures.core(particles=n);points=x[...,17:19].clone()
    points[...,0]=torch.linspace(-100.,100.,n)
    points[...,1]=torch.linspace(-math.pi,math.pi,n)
    a=basis(points[...,0],points[...,1]);b=O.basis(points)
    assert a.shape==(*mask.shape,8,33);assert_close(a,b)
    assert_close(a,basis(points[...,0],points[...,1]+2*math.pi))
    assert_close(a[...,0,0],torch.ones_like(a[...,0,0]))

@pytest.mark.parametrize('kind',['ordinary','zero','concentrated','tiny','huge','singleton'])
def test_two_measures_and_absolute_statistics_values_and_derivatives(kind):
    x,p,mask=fixtures.core(particles=1 if kind=='singleton' else 7)
    e=p[...,3].clone()
    if kind=='zero':e.zero_()
    if kind=='concentrated':e.zero_();e[:,0]=1e8
    if kind=='tiny':e*=1e-25
    if kind=='huge':e*=1e30
    score=torch.linspace(-3,3,e.numel(),dtype=e.dtype).reshape_as(e).requires_grad_();e.requires_grad_()
    psi,w,raw,total,fractions,floor,count=geometry(x[...,17:19],e,mask)
    a,stats=measures(score,mask,raw,total,fractions,floor,count);b,reference=O.weights(score,e,mask)
    assert_close(a,b);assert_close(stats,reference)
    assert_close(a.sum(-1),torch.ones_like(a.sum(-1)))
    assert bool((a[:,1][mask]>=.25/count.to(e.dtype)[:,None].expand_as(e)[mask]-1e-15).all())
    ga=torch.autograd.grad(a.square().sum()+stats.square().sum(),(score,e),retain_graph=True)
    gb=torch.autograd.grad(b.square().sum()+reference.square().sum(),(score,e))
    for u,v in zip(ga,gb):assert_close(u,v,grad=True)

@pytest.mark.parametrize('isolated',['all','real','imag','identity'])
def test_explicit_sums_dense_spatial_kernel_full_eta_mixing_and_all_derivatives(isolated):
    torch.manual_seed(591);x,p,valid=fixtures.core(particles=3)
    points=x[...,17:19].clone().requires_grad_();z=torch.randn(2,3,4,dtype=torch.float64,requires_grad=True)
    raw=torch.rand(2,2,3,dtype=torch.float64,requires_grad=True);mu=raw/raw.sum(-1,keepdim=True)
    field=Field(channels=4,rank=2,eta_modes=8,phi_frequencies=16).double()
    for v in field.parameters():torch.nn.init.normal_(v,0,.2)
    if isolated=='real':field.theta_I.data.zero_()
    if isolated=='imag':field.theta_R.data.zero_()
    if isolated=='identity':field.U.data.zero_()
    psi=basis(points[...,0],points[...,1]);actual,c,filtered,*_=field(z,mu,psi,intermediates=True)
    expected,ec,ef=O.exchange(points,z,mu,field.U,field.D,field.theta_R,field.theta_I)
    kernel=O.spatial(points,z,mu,field.U,field.D,field.theta_R,field.theta_I)
    assert_close(c,ec);assert_close(filtered,ef);assert_close(actual,expected);assert_close(actual,kernel)
    inputs=(points,z,raw,*field.parameters());g=torch.randn_like(actual)
    gradients=[torch.autograd.grad((v*g).sum(),inputs,retain_graph=True) for v in (actual,expected,kernel)]
    for row in gradients[1:]:
        for a,b in zip(gradients[0],row):assert_close(a,b,grad=True)

def test_local_contrast_duplicates_boundary_holes_and_masked_input_gradients():
    x,p,m=fixtures.core(particles=4);points=x[...,17:19].clone();points[:,1]=points[:,0];m[:]=True;m[0,2]=False
    points.requires_grad_();z=torch.randn(2,4,4,dtype=torch.float64,requires_grad=True)
    psi,w,*_=geometry(points,p[...,3],m)
    actual=local_contrast(z,w,m);expected=O.local(points,z,m)
    assert_close(actual,expected)
    g=torch.randn_like(actual)
    a=torch.autograd.grad((actual*g).sum(),(points,z),retain_graph=True);b=torch.autograd.grad((expected*g).sum(),(points,z))
    for u,v in zip(a,b):assert_close(u,v,grad=True)
    assert bool((a[0][~m]==0).all())

def test_independent_whole_model_values_core_and_parameter_gradients_with_explicit_dropout():
    model=ParticleFieldTransformer(width=8,depth=2,channels=4,rank=2,eta_modes=3,phi_frequencies=2,trim=False).double()
    x,p,m=fixtures.core(particles=3);x.requires_grad_();p.requires_grad_()
    masks=fixtures.masks(2,3,8,2);state={n:v for n,v in model.named_parameters()}
    result=model.forward_core(x,p,m,masks=masks,return_states=True)
    expected=O.model(x,p,m,state,depth=2,masks=masks,return_states=True)
    for a,b in zip(result,expected[:4]):assert_close(a,b)
    g=torch.randn_like(result[0]);inputs=(x,p,*model.parameters())
    a=torch.autograd.grad((result[0]*g).sum(),inputs,retain_graph=True)
    b=torch.autograd.grad((expected[0]*g).sum(),inputs)
    for u,v in zip(a,b):assert_close(u,v,grad=True)
