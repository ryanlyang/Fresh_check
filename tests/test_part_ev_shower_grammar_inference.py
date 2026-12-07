import math
import pytest
import torch
from part_ev_shower_grammar.geometry import build_reference,describe
from part_ev_shower_grammar.packing import pack
from part_ev_shower_grammar.inference import infer,health
from part_ev_shower_grammar.oracle import inside_outside,enumerate_assignments


def fixture(n=3,star=False):
    raw=[[1.+i*.03,.2*i,.1*i,2.+i*.2] for i in range(n)]
    if star:raw=[[1.,0.,0.,2.] for _ in range(n)]
    return build_reference(raw,[True]*n)


@pytest.mark.parametrize('n,star',[(1,False),(2,False),(3,False),(3,True),(7,False),(16,True),(128,False)])
def test_inside_outside_and_partition_gradients(n,star):
    torch.manual_seed(14);tree=pack([fixture(n,star)])
    U=torch.randn(tree['V'],2,dtype=torch.double,requires_grad=True)
    G=torch.randn(tree['I'],2,2,dtype=torch.double,requires_grad=True)
    E=torch.randn(tree['E'],2,2,dtype=torch.double,requires_grad=True)
    actual=infer(U,G,E,tree);ref=inside_outside(U,G,E,tree)
    for name in ('logZ','logq','lognu','logeta','logxi'):
        torch.testing.assert_close(getattr(actual,name),getattr(ref,name),rtol=1e-9,atol=1e-10)
    grad=torch.autograd.grad(actual.logZ.sum(),(U,G,E),allow_unused=True,retain_graph=True)
    for g,logp in zip(grad,(actual.logq,actual.logeta,actual.logxi)):
        if g is not None:torch.testing.assert_close(g,logp.exp(),rtol=1e-9,atol=1e-10)
    assert health(actual,tree)[0]
    if n<=3:
        brute=enumerate_assignments(U,G,E,tree)
        for name in ('logZ','logq','lognu','logeta','logxi'):
            torch.testing.assert_close(getattr(actual,name),getattr(brute,name),rtol=1e-9,atol=1e-10)
        a=sum((getattr(actual,k).exp().square().sum() for k in ('logq','lognu','logeta','logxi')))
        b=sum((getattr(brute,k).exp().square().sum() for k in ('logq','lognu','logeta','logxi')))
        ga=torch.autograd.grad(a,(U,G,E),allow_unused=True,retain_graph=True)
        gb=torch.autograd.grad(b,(U,G,E),allow_unused=True)
        for x,y in zip(ga,gb):
            if x is not None and x.numel():torch.testing.assert_close(x,y,rtol=1e-7,atol=1e-9)


def test_mixed_batch_singleton_padding_underflow_no_grad():
    raw=[[1.,0.,0.,2.],[1.,.1,0.,2.],[1.,.2,0.,2.],[1.,.3,0.,2.]]
    trees=[build_reference(raw,mask) for mask in ([0,0,1,0],[1,1,1,1],[1,0,1,0])]
    p=pack(trees)
    U=torch.randn(p['V'],8)*100;G=torch.randn(p['I'],8,8)*100;E=torch.randn(p['E'],8,8)*100
    with torch.no_grad():a=infer(U,G,E,p);b=inside_outside(U,G,E,p)
    torch.testing.assert_close(a.logZ,b.logZ,rtol=2e-5,atol=1e-3)
    for x in (a.logq,a.logeta,a.logxi,a.lognu):assert torch.isfinite(x).all()
    assert not torch.isnan(a.logq.exp()*a.logq).any()


def test_uniform_partition():
    p=pack([fixture(6),fixture(6,True)])
    a=infer(torch.zeros(p['V'],8),torch.zeros(p['I'],8,8),torch.zeros(p['E'],8,8),p)
    for j,s in enumerate(p.scaffolds):
        variables=sum(bool(m) for m in s.members)+s.schedule.vertices
        assert abs(float(a.logZ[j])-variables*math.log(8))<variables*5e-6
