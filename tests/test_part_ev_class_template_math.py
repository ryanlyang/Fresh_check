import copy
import numpy as np
import pytest
import torch
from part_ev_class_template.head import TemplateHead
from part_ev_class_template import matching as M,oracle as O,verification as V

torch.set_num_threads(2)


def fixture(n=7):
    torch.manual_seed(781+n)
    h=TemplateHead(checkpointed=False).double()
    with torch.no_grad():
        h.output.weight.normal_(std=.1)
        h.source_score.weight.normal_(std=.3)
        h.background_score.weight.normal_(std=.3)
        h.delta_score.weight.normal_(std=.3)
        h.target_logits.normal_(std=.3)
    x=torch.randn(2,n,128,dtype=torch.float64,requires_grad=True)
    z=torch.randn(2,128,dtype=torch.float64,requires_grad=True)
    valid=torch.ones(2,n,dtype=torch.bool)
    if n>2:valid[1,1::2]=False
    return h,x,z,valid


def test_full_numerical_oracle_suite():
    result=V.math_checks(torch.device('cpu'))
    assert len(result['cases'])==24 and result['maximum_fit_tolerance_ratio']<1
    assert result['maximum_gradient_error']<1e-7


@pytest.mark.parametrize('n',[1,2,7,8,127,128])
def test_mask_mass_marginals_small_jets_and_backward(n):
    h,x,z,v=fixture(n)
    out,healthy,d=h.forward_details(x,z,v)
    assert bool(healthy.all()) and out.shape==(2,10)
    torch.testing.assert_close(d['source'].sum(-1),torch.ones(2,dtype=x.dtype))
    torch.testing.assert_close(d['target'].sum(-1),torch.ones(2,10,dtype=x.dtype))
    torch.testing.assert_close(d['plan'].plan.sum((-1,-2)),torch.ones(2,10,dtype=x.dtype))
    torch.testing.assert_close(d['plan'].plan.sum((1,2,3)),torch.full((2,),10.,dtype=x.dtype))
    assert torch.equal(d['plan'].plan.masked_select(~v[:,None,:,None]),torch.zeros_like(d['plan'].plan.masked_select(~v[:,None,:,None])))
    assert torch.equal(d['source'][~v],torch.zeros_like(d['source'][~v]))
    (out*torch.arange(10,dtype=x.dtype)).sum().backward()
    assert torch.equal(x.grad[~v],torch.zeros_like(x.grad[~v]))
    assert bool(x.grad.isfinite().all()) and bool(z.grad.isfinite().all())
    if n==1:assert torch.equal(out,torch.zeros_like(out))
    else:
        for name in ('atoms','target_logits'):
            assert float(getattr(h,name).grad.abs().max())>0
        for module in (h.source_score,h.delta_score,h.background_score):
            assert float(module.weight.grad.abs().max())>0


def test_explicit_summaries_and_derivatives():
    h,x,z,v=fixture(3)
    out,healthy,d=h.forward_details(x,z,v)
    features,scalars=O.explicit_summaries(d['x'],d['atoms'],d['source'],d['target'],
        d['proportions'],d['delta'],v,d['cost'],d['plan'],d['reference'])
    torch.testing.assert_close(features,d['features'],rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(scalars,d['scalars'],rtol=1e-8,atol=1e-10)
    probe=torch.randn_like(features);second=torch.randn_like(scalars)
    parameters=(x,z,*h.parameters())
    left=torch.autograd.grad((features*probe).sum()+(scalars*second).sum(),parameters,allow_unused=True,retain_graph=True)
    right=torch.autograd.grad((d['features']*probe).sum()+(d['scalars']*second).sum(),parameters,allow_unused=True)
    for a,b in zip(left,right):
        assert (a is None)==(b is None)
        if a is not None:torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)


def test_checkpoint_segments_and_class_tiling_gradients():
    h,x,z,v=fixture(7);g=copy.deepcopy(h);g.checkpointed=True
    a=h(x,z,v)[0];b=g(x,z,v)[0]
    torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)
    probe=torch.randn_like(a)
    ga=torch.autograd.grad((a*probe).sum(),(x,z,*h.parameters()),retain_graph=True)
    gb=torch.autograd.grad((b*probe).sum(),(x,z,*g.parameters()))
    for actual,expected in zip(gb,ga):torch.testing.assert_close(actual,expected,rtol=1e-7,atol=1e-9)
    _,_,d=h.forward_details(x,z,v)
    parts=[M.match(d['cost'][:,i:i+2],d['source'],d['target'][:,i:i+2],v,checkpointed=False).plan for i in range(0,10,2)]
    torch.testing.assert_close(torch.cat(parts,1),d['plan'].plan,rtol=1e-8,atol=1e-10)


def test_particle_atom_class_permutations_padding_and_batch_independence():
    h,x,z,v=fixture(7);expected=h(x,z,v)[0]
    order=torch.tensor([6,2,0,4,1,5,3])
    torch.testing.assert_close(h(x[:,order],z,v[:,order])[0],expected,rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(h(x[:1],z[:1],v[:1])[0],expected[:1],rtol=1e-8,atol=1e-10)
    padded=torch.cat((x,torch.full((2,3,128),float('nan'),dtype=x.dtype)),1)
    mask=torch.cat((v,torch.zeros(2,3,dtype=torch.bool)),1)
    torch.testing.assert_close(h(padded,z,mask)[0],expected,rtol=1e-8,atol=1e-10)
    g=copy.deepcopy(h);order=torch.tensor([7,0,3,5,1,6,2,4])
    with torch.no_grad():
        g.atoms.copy_(h.atoms[:,order]);g.target_logits.copy_(h.target_logits[:,order])
    torch.testing.assert_close(g(x,z,v)[0],expected,rtol=1e-8,atol=1e-10)
    order=torch.tensor([3,9,0,4,1,6,2,8,5,7])
    with torch.no_grad():
        g.atoms.copy_(h.atoms[order]);g.target_logits.copy_(h.target_logits[order])
    torch.testing.assert_close(g(x,z,v)[0],expected[:,order],rtol=1e-8,atol=1e-10)


def test_smooth_direction_zero_and_large_gradients():
    x=torch.tensor([[0.,0.,0.],[1e30,-1e30,0.],[1e-9,0.,0.]],requires_grad=True)
    y=M.direction(x);(y*torch.tensor([1.,2.,3.])).sum().backward()
    assert bool(y.isfinite().all()) and bool(x.grad.isfinite().all())
    q=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(M.direction,(q,),eps=1e-6,atol=1e-9,rtol=1e-7)
    q=torch.zeros(2,3,dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(M.direction,(q,),eps=1e-9,atol=1e-5,rtol=1e-7)


def test_primitive_mass_splitting():
    c=torch.tensor([[[[.1,.8],[1.2,.3]]]],dtype=torch.float64)
    a=torch.tensor([[.4,.6]],dtype=c.dtype);b=torch.tensor([[[.3,.7]]],dtype=c.dtype)
    p=M.match(c,a,b,torch.ones(1,2,dtype=torch.bool),checkpointed=False).plan
    split=M.match(c[:,:,[0,0,1]],torch.tensor([[.2,.2,.6]],dtype=c.dtype),b,
        torch.ones(1,3,dtype=torch.bool),checkpointed=False).plan
    torch.testing.assert_close(split[:,:,:2].sum(-2),p[:,:,0],rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(split[:,:,2],p[:,:,1],rtol=1e-8,atol=1e-10)


def test_head_gradcheck_views_masses_and_scoring():
    h,x,z,v=fixture(2)
    assert torch.autograd.gradcheck(lambda a,b:h(a,b,v)[0],(x,z),fast_mode=True,eps=1e-6,atol=1e-9,rtol=1e-7)


def test_degenerate_atoms_empty_input_and_bad_mass():
    h,x,z,v=fixture(3)
    with torch.no_grad():h.atoms.zero_()
    assert not bool(h(x,z,v)[1].all())
    with pytest.raises(ValueError,match='valid'):h(x,z,torch.zeros_like(v))
    bad=M.match(torch.ones(1,1,3,2),torch.ones(1,3),torch.full((1,1,2),.5),
        torch.ones(1,3,dtype=torch.bool),checkpointed=False)
    assert not bool(bad.healthy.all())
    with pytest.raises(ValueError,match='ceiling'):
        O.converged(np.array([[0.,2.],[1.,0.]]),np.array([.4,.6]),np.array([.7,.3]),ceiling=1)


def test_extreme_mass_scores_duplicate_atoms_and_zero_particle_views():
    h,x,z,v=fixture(7)
    with torch.no_grad():
        h.source_score.weight.fill_(1e4);h.background_score.weight.fill_(-1e4)
        h.delta_score.weight.fill_(1e4)
        h.target_logits.copy_(torch.tensor([8.,-8.]*4).expand_as(h.target_logits))
        h.atoms[:,1].copy_(h.atoms[:,0]+1e-10)
    out,flags,d=h.forward_details(x,z,v)
    assert bool(flags.all()) and bool(out.isfinite().all())
    assert bool((d['source'][v]>=.5/7-1e-12).all())
    assert bool((d['proportions']>=.5/8).all())
    out.square().sum().backward()
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in h.parameters())
    with torch.no_grad():h.particle_out.weight.zero_();h.particle_out.bias.zero_()
    _,flags,d=h.forward_details(x,z,v)
    assert bool(flags.all()) and torch.equal(d['x'],torch.zeros_like(d['x']))
