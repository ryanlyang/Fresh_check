from collections import Counter
from itertools import combinations
import math
import pytest
import torch
from part_ev_decay_hypotheses import geometry as G,verification as V
from part_ev_decay_hypotheses.head import DecayHead
from part_ev_decay_hypotheses.hypotheses import Tables
from part_ev_decay_hypotheses.pooling import FamilyPool,log_support,initial,merge,finish
from part_ev_decay_hypotheses.oracles import dense_pool

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def physical(batch,n):
    p=torch.randn(batch,n,4,dtype=torch.float64)
    p[...,3]=p[...,:3].square().sum(-1).sqrt()+1
    return p

def test_full_fp64_slot_gru_locality_combinations_gradient_oracles():
    assert V.oracle(torch.device('cpu'))['attached_locality_gradients']

def test_authoritative_membership_conservation_content_gram_and_all_gradients():
    torch.manual_seed(9)
    a=torch.rand(2,4,8,dtype=torch.float64,requires_grad=True)
    h=torch.randn(2,4,128,dtype=torch.float64,requires_grad=True)
    p=physical(2,4).requires_grad_();valid=torch.tensor([[1,0,1,1],[1,0,0,0]],dtype=torch.bool)
    got=G.reduce(a,h,p,valid);rows=[]
    for b in range(2):
        indexes=valid[b].nonzero().flatten().tolist()
        weights=torch.stack([a[b,i]/a[b,i].sum() for i in indexes])
        n=torch.stack([sum(weights[i,s] for i in range(len(indexes))) for s in range(8)])
        momenta=torch.stack([sum(weights[i,s]*p[b,indexes[i]] for i in range(len(indexes))) for s in range(8)])
        gram=torch.stack([torch.stack([sum(weights[i,s]*weights[i,t] for i in range(len(indexes))) for t in range(8)]) for s in range(8)])
        content=torch.stack([sum(weights[i,s]*h[b,indexes[i]] for i in range(len(indexes)))/(n[s]+.1) for s in range(8)])
        rows.append((n,momenta,gram,content))
    expected=[torch.stack([r[i] for r in rows]) for i in range(4)]
    actual=[got.occupancy,got.momenta,got.gram,got.content]
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
    ga=torch.autograd.grad(sum(t.square().mean() for t in actual),(a,h,p),retain_graph=True)
    ge=torch.autograd.grad(sum(t.square().mean() for t in expected),(a,h,p))
    for x,y in zip(ga,ge):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(got.momenta.sum(1),got.jet,rtol=1e-10,atol=1e-10)
    assert not torch.allclose((got.momenta/got.occupancy[...,None]).sum(1),got.jet)

def test_masked_nan_inf_sanitized_before_norms_and_physics():
    head=DecayHead(checkpointed=False).double()
    x=torch.randn(2,3,128,dtype=torch.float64);p=physical(2,3);z=torch.randn(2,128,dtype=torch.float64)
    valid=torch.tensor([[1,0,1],[1,0,0]],dtype=torch.bool)
    x[~valid]=torch.nan;p[~valid]=torch.inf;x.requires_grad_();p.requires_grad_()
    views=head.views(x,z,p,valid);assert views.healthy and views.raw.isfinite().all()
    grad=torch.autograd.grad(views.raw.square().sum(),(x,p))
    assert all(v.isfinite().all() for v in grad)
    assert not grad[0][~valid].count_nonzero() and not grad[1][~valid].count_nonzero()

def test_tiny_zero_lightlike_and_negative_mass_contract():
    assert V.physical_contract(torch.device('cpu'))['zero_lightlike_gradients']
    x=torch.tensor([0.,1e-30,1.,25.],dtype=torch.float64,requires_grad=True)
    expected=x/(torch.sqrt(x+1e-6)+.001)
    torch.testing.assert_close(G.root(x),expected)
    assert torch.autograd.grad(G.root(x).sum(),x)[0].isfinite().all()
    assert G.root(x)[1]>0  # No cancellation sqrt(x+mu^2)-mu.
    negative_energy=torch.tensor([[0.,0.,0.,-1.]],dtype=torch.float64)
    assert not G.physical_health(negative_energy)[0]

def test_exact_twelve_feature_order_by_hand_and_overlap():
    p=torch.zeros(1,8,4,dtype=torch.float64);p[0,1]=torch.tensor([3.,4.,0.,13.]);p[0,2,3]=2
    gram=torch.eye(8,dtype=torch.float64)[None];u=torch.eye(8,dtype=torch.float64)[1:2];v=torch.eye(8,dtype=torch.float64)[2:3]
    actual,pu,pv,h=G.composite(p,gram,u,v,p.sum(1));assert h
    root=lambda x:x/(math.sqrt(x+1e-6)+.001)
    m=root(200);ma=root(144);mb=root(4)
    expected=torch.tensor([math.log1p(root(25)),math.log1p(m),math.log(16),15/16,m/16,
        (ma+mb)/(m+1),abs(ma-mb)/(m+1),ma*mb/(m+1)**2,2/16,0,1,0],dtype=torch.float64)
    torch.testing.assert_close(actual[0,0],expected,rtol=1e-9,atol=1e-10)
    reverse=G.composite(p,gram,v,u,p.sum(1))[0]
    torch.testing.assert_close(actual,reverse,rtol=1e-9,atol=1e-10)
    gram[:]=1
    assert G.composite(p,gram,u,v,p.sum(1))[0][0,0,-1]==pytest.approx(1,abs=2e-8)

def test_complete_hypothesis_counts_roles_disjointness_and_lookup_buffers():
    t=Tables();assert len(t.pair_indices)==21 and len(t.nested_indices)==len(t.twopair_indices)==105
    assert Counter(tuple(sorted(row)) for row in t.nested_indices.tolist())=={triplet:3 for triplet in combinations(range(1,8),3)}
    assert Counter(tuple(sorted(row)) for row in t.twopair_indices.tolist())=={quad:3 for quad in combinations(range(1,8),4)}
    assert all(len(set(row))==4 for row in t.twopair_indices.tolist())
    saved=t.state_dict();saved['nested_lookup']=saved['nested_lookup'].roll(1)
    with pytest.raises(ValueError,match='table changed'):t.load_state_dict(saved,strict=True)

@pytest.mark.parametrize('n,allowed',[(1,[False,False,False]),(2,[True,False,False]),(3,[True,True,False]),(4,[True,True,True])])
def test_support_arity_no_background_no_squared_pair_support(n,allowed):
    tables=Tables();rho=torch.full((2,8),.7,dtype=torch.float64)
    for f,yes in zip(('pair','nested','twopair'),allowed):
        idx=getattr(tables,f+'_indices');log=log_support(rho,idx,torch.tensor([n,n]))
        assert bool(log.isfinite().all())==yes
        if yes:torch.testing.assert_close(log.exp(),torch.full_like(log,.7**idx.shape[-1]))

@pytest.mark.parametrize('chunk',[1,7,21,32,105])
def test_pool_dense_gradient_null_mean_calibration_and_duplicate_invariance(chunk):
    torch.manual_seed(12);pool=FamilyPool().double();emb=torch.randn(2,21,64,dtype=torch.float64,requires_grad=True)
    z=torch.randn(2,128,dtype=torch.float64,requires_grad=True);lr=torch.randn(2,21,dtype=torch.float64,requires_grad=True)
    q=pool.queries(z);state=initial(q)
    for start in reversed(range(0,21,chunk)):state=merge(state,pool.statistics(emb[:,start:start+chunk],q,lr[:,start:start+chunk],21))
    actual=finish(state);expected=dense_pool(pool,emb,z,lr,21)
    params=(emb,z,lr,*pool.parameters())
    for x,y in zip(actual,expected):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
    a=torch.autograd.grad(sum(t.square().sum() for t in actual),params,retain_graph=True)
    b=torch.autograd.grad(sum(t.square().sum() for t in expected),params,retain_graph=True)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
    duplicate=dense_pool(pool,emb.repeat(1,2,1),z,lr.repeat(1,2),42)
    for x,y in zip(expected,duplicate):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
    with torch.no_grad():pool.key.weight.zero_();pool.query.weight.zero_();pool.offset.zero_()
    assert torch.allclose(dense_pool(pool,emb,z,torch.zeros_like(lr),21)[1],torch.full((2,2),.5,dtype=torch.float64))

def test_all_null_tiny_rho_extreme_unsupported_scores_and_finite_backward():
    pool=FamilyPool().double();emb=torch.randn(1,3,64,dtype=torch.float64,requires_grad=True);z=torch.randn(1,128,dtype=torch.float64,requires_grad=True)
    rho=torch.zeros(1,8,dtype=torch.float64,requires_grad=True);indices=torch.tensor([[1,2],[3,4],[5,6]])
    q=pool.queries(z);log=log_support(rho,indices,torch.tensor([7]))
    state=merge(initial(q),pool.statistics(emb,q,log,3));g,p=finish(state)
    assert not g.count_nonzero() and not p.count_nonzero()
    grads=torch.autograd.grad(g.sum()+p.sum(),(emb,z,rho,*pool.parameters()))
    assert all(v.isfinite().all() for v in grads)
    tiny=torch.full((1,8),1e-100,dtype=torch.float64,requires_grad=True)
    log=log_support(tiny,indices,torch.tensor([7]));assert log.isfinite().all()
    (g,p)=finish(merge(initial(q),pool.statistics(emb,q,log,3)))
    assert torch.autograd.grad(g.sum()+p.sum(),tiny)[0].isfinite().all()
