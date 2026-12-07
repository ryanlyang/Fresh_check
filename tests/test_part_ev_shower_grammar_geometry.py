from copy import deepcopy
import math
import itertools
import pytest
import torch
from part_ev_shower_grammar.geometry import build_reference
from part_ev_shower_grammar.schedule import make_schedule,validate_schedule
from part_ev_shower_grammar.packing import pack
from part_ev_shower_grammar.inference import infer
from part_ev_shower_grammar.oracle import inside_outside
from part_ev_shower_grammar.stress import comb


@pytest.mark.parametrize('n',[1,2,3,17,64,128])
def test_zero_energy_duplicates_and_holes(n):
    s=build_reference([[0.,0,0,0.]]*n,[1]*n)
    if n>1:assert len(s.children[s.root])==n and s.schedule.vertices==1
    assert len([m for m in s.members if m])==(1 if n==1 else n+1)
    if n>1:
        assert abs(sum(s.node_weights)-1)<1e-12 and abs(sum(s.edge_weights)-1)<1e-12
    hole=build_reference([[float('nan')]*4]*(n-1)+[[1.,0,0,2.]],[0]*(n-1)+[1])
    assert hole.root==n-1 and hole.schedule.vertices==0


def test_near_tie_transitive_multiway_and_permutation():
    raw=[[math.cos(a),math.sin(a),0.,2.] for a in (0,5e-7,1e-6,1.)]
    reference=build_reference(raw,[1]*4)
    assert any(set(c)=={0,1,2} for c in reference.children)
    expected={tuple(sorted(m)) for m in reference.members if m}
    for order in itertools.permutations(range(4)):
        s=build_reference([raw[i] for i in order],[1]*4)
        assert {tuple(sorted(order[i] for i in m)) for m in s.members if m}==expected


def test_deep_comb_batched_marginals_different_state_mode_counts():
    raw=[[1.,.03*i,.01*i,2.+i*.1] for i in range(128)]
    s=comb(raw,[1]*128);assert s.height[s.root]==127
    p=pack([s]);assert max(x['round'] for x in p['phases'])<16
    torch.manual_seed(19)
    U=torch.randn(p['V'],3,dtype=torch.double,requires_grad=True)
    G=torch.randn(p['I'],3,2,dtype=torch.double,requires_grad=True)
    E=torch.randn(p['E'],2,3,dtype=torch.double,requires_grad=True)
    a=infer(U,G,E,p);b=inside_outside(U,G,E,p)
    for k in ('logZ','logq','lognu','logeta','logxi'):torch.testing.assert_close(getattr(a,k),getattr(b,k),rtol=1e-9,atol=1e-10)


@pytest.mark.parametrize('tamper',['edge','unary','root','orientation','ordering'])
def test_invalid_schedule_rejected_before_device_gathers(tamper):
    s=comb([[1.,.1*i,0.,2.] for i in range(17)],[1]*17);schedule=deepcopy(s.schedule)
    event=schedule.phases[0]['events'][0]
    if tamper=='edge':event['e1']=-1
    elif tamper=='unary':event['uo']=0
    elif tamper=='root':schedule.root=-1
    elif tamper=='orientation':event['o1']=not event['o1']
    else:schedule.phases[0]['round']=16
    with pytest.raises(ValueError):validate_schedule(schedule,s.schedule.edges[:s.schedule.vertices-1])


def test_child_exchange_leaves_potentials_and_marginals_unchanged():
    s=build_reference([[1.,.1*i,0.,2.] for i in range(7)],[1]*7);other=deepcopy(s)
    for children in other.children:children.reverse()
    a=pack([s]);b=pack([other]);torch.manual_seed(42)
    U=torch.randn(a['V'],3,dtype=torch.double);G=torch.randn(a['I'],3,2,dtype=torch.double)
    E=torch.randn(a['E'],2,3,dtype=torch.double)
    left=infer(U,G,E,a)
    edgea=[tuple(e) for e in a['edges'].tolist()];edgeb=[tuple(e) for e in b['edges'].tolist()]
    order=[edgea.index(e) for e in edgeb]
    # Rebuild mode schedule to match reordered physical-edge serialization.
    internals=[i for i,m in enumerate(s.members) if m and s.children[i]];index={v:i for i,v in enumerate(internals)}
    mode_edges=[(index[p],index[c]) for p in range(len(other.children)) for c in other.children[p] if c in index]
    other.schedule=make_schedule(len(internals),mode_edges,index[s.root]);b=pack([other])
    right=infer(U,G,E[order],b)
    torch.testing.assert_close(left.logZ,right.logZ);torch.testing.assert_close(left.logq,right.logq)
    torch.testing.assert_close(left.logeta,right.logeta);torch.testing.assert_close(left.logxi[order],right.logxi)
