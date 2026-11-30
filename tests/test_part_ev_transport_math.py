import math
import pytest
import torch
from torch.nn import functional as F
from part_ev_transport.normalization import transport,coordinate
from part_ev_transport.oracles import positive
from part_ev_transport.budget import SenderBudget
from part_ev_transport.verification import oracle

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def case(n=7):
    torch.manual_seed(77)
    valid=torch.ones(2,n,dtype=torch.bool)
    if n>1:valid[1,1::2]=False
    s=torch.randn(2,8,n,n,dtype=torch.float64,requires_grad=True)
    z=torch.randn(2,8,n,dtype=torch.float64,requires_grad=True)
    c=.05+.95*valid.sum(-1).double()[:,None,None]*z.masked_fill(~valid[:,None],-torch.inf).softmax(-1)
    lc=c.log().masked_fill(~valid[:,None],0)
    return s,z,lc,valid

def test_fp64_independent_outputs_gradients_chunks_and_coupling():
    assert oracle(torch.device('cpu'))['independent_positive']

def test_budget_independent_formula_masked_nonfinite_and_all_parameter_gradients():
    torch.manual_seed(33);network=SenderBudget().double()
    valid=torch.tensor([[1,0,1,1],[1,0,0,0]],dtype=torch.bool)
    x=torch.randn(4,2,128,dtype=torch.float64,requires_grad=True)
    bad=x.detach().clone();bad.transpose(0,1)[~valid]=float('nan');bad.requires_grad_()
    got,h=network(bad,valid);assert h
    safe=x.transpose(0,1).masked_fill(~valid[...,None],0)
    mean=safe.mean(-1,keepdim=True);var=((safe-mean)**2).mean(-1,keepdim=True)
    normalized=(safe-mean)/(var+1e-5).sqrt();normalized=normalized.masked_fill(~valid[...,None],0)
    context=normalized.sum(1)/valid.sum(-1,keepdim=True)
    features=torch.cat((normalized,context[:,None].expand_as(normalized)),-1)
    hidden=F.gelu(F.linear(features,network.input.weight,network.input.bias))
    z=F.linear(hidden,network.output.weight).transpose(1,2)
    c=.05+.95*valid.sum(-1).double()[:,None,None]*z.masked_fill(~valid[:,None],-torch.inf).softmax(-1)
    expected=c.log().masked_fill(~valid[:,None],0)
    torch.testing.assert_close(got,expected,rtol=1e-9,atol=1e-10)
    probe=torch.randn_like(got)
    a=torch.autograd.grad((got*probe).sum(),(bad,*network.input.parameters(),network.output.weight),retain_graph=True)
    b=torch.autograd.grad((expected*probe).sum(),(x,*network.input.parameters(),network.output.weight))
    for ga,gb in zip(a,b):
        assert ga.isfinite().all();torch.testing.assert_close(ga,gb,rtol=1e-9,atol=1e-10)
    capacity=got.exp().masked_fill(~valid[:,None],0)
    torch.testing.assert_close(capacity.sum(-1),valid.sum(-1)[:,None].expand(-1,8).double())
    assert capacity.masked_select(valid[:,None].expand_as(capacity)).min()>=.05
    assert network.output.bias is None and sum(p.numel() for p in network.parameters())==8488

@pytest.mark.parametrize('n',[1,2,3,7])
def test_padding_finite_unused_backward_and_row_mass(n):
    s,z,lc,v=case(n);pair=v[:,None,:,None]&v[:,None,None,:]
    with torch.no_grad():s.masked_fill_(~pair,float('nan'))
    t,h=transport(s,lc,v);assert h and t.isfinite().all()
    torch.testing.assert_close(t.sum(-1),v[:,None].expand(-1,8,-1).double())
    assert not t.masked_select(~pair).count_nonzero()
    grad=torch.autograd.grad((t*torch.randn_like(t)).sum(),(s,z))
    assert all(g.isfinite().all() for g in grad)
    assert not grad[0].masked_select(~pair).count_nonzero()

def test_large_scores_underflow_and_failure_health():
    s,z,lc,v=case(3);s=(s.detach()*10000).requires_grad_()
    t,h=transport(s,lc,v);assert h and t.isfinite().all()
    assert torch.autograd.grad(t.square().sum(),s)[0].isfinite().all()
    with torch.no_grad():s[0,0,0,0]=float('inf')
    assert not transport(s,lc,v)[1]

def test_row_shift_invariance_column_shift_not_invariant_and_tau_zero():
    s,z,lc,v=case(3);t,_=transport(s,lc,v)
    shifted,_=transport(s+torch.randn(2,8,3,1,dtype=s.dtype),lc,v)
    torch.testing.assert_close(t,shifted,rtol=1e-9,atol=1e-10)
    shifted,_=transport(s+torch.randn(2,8,1,3,dtype=s.dtype),lc,v)
    assert not torch.allclose(t,shifted)
    ordinary=s.masked_fill(~v[:,None,None],-torch.inf).softmax(-1).masked_fill(~v[:,None,:,None],0)
    torch.testing.assert_close(transport(s,lc,v,tau=0.)[0],ordinary,rtol=1e-9,atol=1e-10)

def test_uniform_and_analytic_converged_identical_rows_and_relaxed_columns():
    v=torch.ones(1,3,dtype=torch.bool);s=torch.zeros(1,1,3,3,dtype=torch.float64);lc=torch.zeros(1,1,3,dtype=s.dtype)
    torch.testing.assert_close(transport(s,lc,v)[0],torch.full_like(s,1/3))
    s[:]=torch.tensor([8.,1.,-2.]);capacity=torch.tensor([[[.05,.25,2.7]]],dtype=s.dtype)
    got,_=transport(s,capacity.log(),v,iterations=200)
    expected=(s/2+.5*capacity.log().unsqueeze(-2)).softmax(-1)
    torch.testing.assert_close(got,expected,rtol=1e-9,atol=1e-10)
    assert (got.sum(-2)>capacity).any()  # Not a hard quota/cap.

def test_only_other_receivers_in_same_jet_and_head_are_coupled():
    s,z,lc,v=case(3);t,_=transport(s,lc,v)
    grad=torch.autograd.grad(t[0,0,1,0],s,retain_graph=True)[0]
    assert grad[0,0,0].abs().sum()>0
    assert not grad[1].count_nonzero() and not grad[0,1:].count_nonzero()
    soft=s.softmax(-1)
    grad=torch.autograd.grad(soft[0,0,1,0],s)[0]
    assert not grad[0,0,0].count_nonzero()

def test_mixture_limits_padded_native_rows_and_no_renormalization():
    s,z,lc,v=case();p=s.masked_fill(~v[:,None,None],-torch.inf).softmax(-1)
    for gate in (-float('inf'),float('inf')):
        mixed,t,h=coordinate(s,p,lc,torch.full((8,),gate,dtype=s.dtype),v,checkpointed=False)
        assert h
        expected=p if gate<0 else torch.where(v[:,None,:,None],t,p)
        torch.testing.assert_close(mixed,expected,rtol=1e-9,atol=1e-10)
