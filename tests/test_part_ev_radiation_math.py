"""Independent finite programs, physical symmetries and controlled kernel tests."""
from copy import deepcopy
import math
import pytest
import torch
from part_ev_radiation import geometry as G,axes as A,antenna as K,oracle as O,verification as V,runtime as R
from part_ev_radiation.head import RadiationHead

torch.set_num_threads(1)


def sample(n=7,kind='ordinary'):
    values=V.fixture(n,kind,torch.device('cpu'))
    x=torch.randn(1,n,32,dtype=torch.float64)*.15
    return x,values[2].transpose(1,2).double(),values[3][:,0]


@pytest.mark.parametrize('n',[1,2,3,7,17,128])
@pytest.mark.parametrize('kind',V.KINDS)
def test_complete_physical_boundaries_have_finite_attached_gradients(n,kind):
    x,p,mask=sample(n,kind);x.requires_grad_()
    a,f,g,m=V.fast_core(x,p,mask)
    grad=torch.autograd.grad(f.square().mean()+g.sum()+m.sum(),x)[0]
    assert grad.isfinite().all() and f.shape==(1,6,356)
    if n<3 or kind=='coincident':assert not g.any()
    if kind=='roundoff':assert G.prepare(p,mask)['lifted'].any()


@pytest.mark.parametrize('alternative',[False,True])
def test_independent_full_scalar_program_values_and_vector_context_gradients(alternative):
    x,p,mask=sample(5);x.requires_grad_();p.requires_grad_()
    geom=G.prepare(p,mask);a=A.refine(x,geom,checkpointed=False)
    f,g,m,_=K.tile(x,geom,a,K.PAIRS,alternative=alternative)
    b,sf,sg,sm=O.core(x,p,mask,alternative=alternative)
    for left,right in ((a['p'],b['p']),(a['m'],b['m']),(f,sf),(g,sg),(m,sm)):
        torch.testing.assert_close(left,right,rtol=1e-8,atol=1e-9)
    probe=torch.randn_like(f)
    left=torch.autograd.grad((f*probe).sum()+g.sum(),(x,p));right=torch.autograd.grad((sf*probe).sum()+sg.sum(),(x,p))
    for l,r in zip(left,right):torch.testing.assert_close(l,r,rtol=1e-6,atol=1e-8)


def test_particle_axis_endpoint_permutations_and_checkpointed_gradients():
    x,p,mask=sample(7);x.requires_grad_();geom=G.prepare(p,mask)
    a,f,g,m=V.fast_core(x,p,mask)
    order=torch.tensor([6,2,0,5,1,4,3])
    pa,pf,pg,pm=V.fast_core(x[:,order],p[:,order],mask[:,order])
    torch.testing.assert_close(pf,f,rtol=1e-8,atol=1e-9)
    torch.testing.assert_close(pa['m'],a['m'][:,order],rtol=1e-8,atol=1e-9)
    seed=A.seeds(geom);axes_order=torch.tensor([2,0,3,1])
    shuffled=(seed[0][:,axes_order],seed[1][:,:,axes_order],seed[2][:,axes_order],seed[3][:,axes_order],seed[4][:,axes_order])
    aa=A.refine(x,geom,checkpointed=False,seed_data=shuffled)
    torch.testing.assert_close(aa['p'],a['p'][:,axes_order],rtol=1e-8,atol=1e-9)
    ff,gg,_,_=K.tile(x,geom,a,((1,0),))
    torch.testing.assert_close(ff,f[:,:1],rtol=1e-8,atol=1e-9)
    ca,cf,cg,cm=V.fast_core(x,p,mask,checkpointed=True)
    torch.testing.assert_close(cf,f,rtol=1e-8,atol=1e-9)
    l=torch.autograd.grad(cf.square().mean()+cg.sum(),x)[0]
    r=torch.autograd.grad(f.square().mean()+g.sum(),x)[0]
    torch.testing.assert_close(l,r,rtol=1e-6,atol=1e-8)


def test_duplicate_seed_anchor_shares_the_conditional_vector_gradient():
    p=torch.tensor([[[4.,0.,.1,5.],[4.,0.,.1,5.],[.2,1.,.1,2.]]],dtype=torch.float64,requires_grad=True)
    valid=torch.ones(1,3,dtype=torch.bool);g=G.prepare(p,valid);seed,tau,active,ties,margins=A.seeds(g)
    assert ties[0,0]==2 and margins[0,0]==0
    torch.testing.assert_close(tau[0,:,0],p.new_tensor([.5,.5,0.]))
    gradient=torch.autograd.grad(seed[0,0,0],p)[0]
    torch.testing.assert_close(gradient[0,:,0],p.new_tensor([.5,.5,0.]))


def test_geometry_is_azimuth_and_longitudinal_boost_invariant_in_fixed_cells():
    x,p,mask=sample();a,f,g,m=V.fast_core(x,p,mask)
    theta=.7;boost=.4;rot=p.clone()
    rot[...,0]=p[...,0]*math.cos(theta)-p[...,1]*math.sin(theta)
    rot[...,1]=p[...,0]*math.sin(theta)+p[...,1]*math.cos(theta)
    rot[...,2]=p[...,2]*math.cosh(boost)+p[...,3]*math.sinh(boost)
    rot[...,3]=p[...,3]*math.cosh(boost)+p[...,2]*math.sinh(boost)
    _,ff,gg,mm=V.fast_core(x,rot,mask)
    torch.testing.assert_close(ff,f,rtol=1e-8,atol=1e-9)
    torch.testing.assert_close(gg,g,rtol=1e-8,atol=1e-9)


def test_equal_additive_contour_and_single_emission_keep_relative_amplitude():
    proof=V.collision();amp=V.amplitude_probe(torch.device('cpu'))
    assert abs(proof['additive'][0]-proof['additive'][1])<1e-10
    assert abs(proof['relative'][0]-proof['relative'][1])>.05
    assert amp['normalized_patterns_identical'] and amp['fixed_axes_single_observed_radiator']


def test_nearly_collinear_distance_matches_independent_series():
    y=1e-10;p=-2e-10
    expected=(y*y+p*p)/2+(y**4-p**4)/24
    actual=G.distance(torch.tensor(y,dtype=torch.float64),torch.tensor(p,dtype=torch.float64),0.,0.)
    torch.testing.assert_close(actual,actual.new_tensor(expected),atol=1e-35,rtol=1e-12)


@pytest.mark.parametrize('kind',['negative','spacelike','nonfinite','huge'])
def test_invalid_valid_vectors_fail_but_padding_is_masked_before_arithmetic(kind):
    p=torch.tensor([[[1.,0.,0.,2.],[.2,.1,0.,1.]]],dtype=torch.float64)
    if kind=='negative':p[0,0,3]=-1
    if kind=='spacelike':p[0,0,3]=.5
    if kind=='nonfinite':p[0,0,0]=float('nan')
    if kind=='huge':p[0,0,0]=1e308
    with pytest.raises(FloatingPointError):G.prepare(p,torch.ones(1,2,dtype=torch.bool))
    row=G.prepare(p,torch.tensor([[False,True]]))
    assert row['p'].isfinite().all() and row['n'].item()==1


def test_exact_native_and_composite_causal_lift_policies():
    p=torch.tensor([[[1.,0.,0.,1-5e-6]]],dtype=torch.float64);valid=torch.ones(1,1,dtype=torch.bool)
    g=G.coordinates(p,valid);assert g['lifted'].item() and g['p'][0,0,3]==1
    with pytest.raises(FloatingPointError):G.coordinates(p,valid,composite=True)
    p[...,3]=1-5e-13
    assert G.coordinates(p,valid,composite=True)['lifted'].item()


def test_empty_assignment_columns_do_not_fabricate_independent_support():
    x,p,valid=sample();g=G.prepare(p,valid);a=A.refine(x,g,checkpointed=False)
    a['m']=a['m']*0
    f,gate,mass,details=K.tile(x,g,a,K.PAIRS)
    assert not gate.any() and not f.any() and not mass.any()
    assert details['pi_a'].isfinite().all()


def test_nonzero_readout_can_use_antenna_amplitude_without_native_or_endpoint_context():
    head=RadiationHead(checkpointed=False)
    with torch.no_grad():
        for p in head.parameters():p.zero_()
        head.norm.weight.fill_(1)
        head.pair_hidden.weight[0,128]=1  # First B(R) channel, not endpoints or native context.
        head.pair_middle.weight[0,0]=1;head.pair_out.weight[0,0]=1
        head.fusion_hidden.weight[0,128]=1;head.output.weight[0,0]=1
    x,p,valid=sample(7);h=torch.zeros(1,7,128);z=torch.zeros(1,128)
    p.requires_grad_();out,_=head.forward_details(h,z,p.transpose(1,2),valid)
    gradient=torch.autograd.grad(out[0,0],p)[0]
    assert out[0,0]!=0 and gradient.isfinite().all() and gradient.abs().max()>0


def test_soft_count_view_survives_when_pt_view_mass_becomes_tiny():
    p=torch.tensor([[[10.,0.,0.,10.],[9.,4.,0.,10.],[1e-8,0.,0.,1e-8]]],dtype=torch.float64)
    g=G.prepare(p,torch.ones(1,3,dtype=torch.bool));x=torch.zeros(1,3,32,dtype=torch.float64)
    a=dict(y=x.new_zeros(1,4),phi=x.new_tensor([[0.,.4,0.,0.]]),support=x.new_tensor([[10.,10.,0.,0.]]),
        neff=x.new_tensor([[1.,1.,0.,0.]]),active=torch.tensor([[True,True,False,False]]),
        m=x.new_tensor([[[1.,0.,0.,0.],[0.,1.,0.,0.],[.5,.5,0.,0.]]]),c=x.new_zeros(1,4,32),supported=torch.tensor([True]))
    _,_,_,d=K.tile(x,g,a,((0,1),))
    assert d['base_weights'][0,0,1,2]>.3
    assert d['base_weights'][0,0,0,2]<1e-8


def test_full_remote_math_gate_runs_on_cpu_without_claiming_gpu_evidence():
    row=V.math_checks(torch.device('cpu'))
    assert row['passed'] and len(row['cases'])==42 and row['maximum_gradient_error']<1e-6
