from copy import deepcopy
import pytest
import torch
from part_ev_shower_grammar.backend import OracleBackend
from part_ev_shower_grammar.model import build_model,head_key
from part_ev_shower_grammar.geometry import build_reference
from part_ev_shower_grammar.packing import pack
from part_ev_shower_grammar.features import GrammarHead


def inputs(n=7,b=2):
    torch.manual_seed(303);v=torch.randn(b,4,n);v[:,3]=v[:,:3].square().sum(1).sqrt()+1
    return [torch.zeros(b,2,n),torch.randn(b,17,n),v,torch.ones(b,1,n,dtype=torch.bool)]


def test_capacity_rng_identity_and_trainable_head():
    torch.set_num_threads(2);torch.manual_seed(101);control=build_model('control',trim=False)
    rng=torch.get_rng_state().clone();torch.manual_seed(101);candidate=build_model(trim=False,backend=OracleBackend())
    assert torch.equal(torch.get_rng_state(),rng)
    common={k:v for k,v in candidate.state_dict().items() if not head_key(k)}
    for k,v in control.state_dict().items():assert torch.equal(common[k],v)
    assert sum(p.numel() for p in candidate.parameters())==2481678
    assert len([n for n,_ in candidate.named_parameters() if head_key(n)])==19
    xs=inputs();outputs=[];gradients=[]
    for m in (control,candidate):
        m.train();torch.manual_seed(772);out=m(*xs);out.square().mean().backward();outputs.append(out.detach())
        gradients.append({n:p.grad for n,p in m.named_parameters() if not head_key(n)})
    torch.testing.assert_close(*outputs,rtol=1e-5,atol=1e-6)
    for k in gradients[0]:torch.testing.assert_close(gradients[0][k],gradients[1][k],rtol=1e-4,atol=1e-5)
    with torch.no_grad():candidate.mod.shower_grammar.output.weight.normal_(std=.02)
    candidate.zero_grad(set_to_none=True);candidate(*xs).square().mean().backward()
    for n,p in candidate.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),n
        if head_key(n):assert p.grad.abs().max()>0,n
    assert candidate.mod.geometry_executor.active is None
    candidate.mod.geometry_executor.shutdown()


def test_active_permutation_padding_two_forward_lifetime_singleton():
    torch.set_num_threads(2);model=build_model(trim=False,backend=OracleBackend()).eval()
    with torch.no_grad():model.mod.shower_grammar.output.weight.normal_(std=.02)
    xs=inputs(9);xs[3][1,0,1::2]=False
    expected=model(*xs);permutation=torch.randperm(9);actual=model(*(x[:,:,permutation] for x in xs))
    torch.testing.assert_close(expected,actual,rtol=2e-4,atol=2e-5)
    second=model(*inputs(5));(expected.square().mean()+second.square().mean()).backward()
    assert model.mod.geometry_executor.started==model.mod.geometry_executor.completed==3
    H=torch.randn(1,3,128,requires_grad=True);z=torch.randn(1,128,requires_grad=True)
    tree=pack([build_reference([[1,0,0,2]]*3,[0,1,0])]);head=model.mod.shower_grammar
    assert head(H,z,tree).eq(0).all()
    model.mod.geometry_executor.shutdown()


def test_head_marginal_oracle_gradients(monkeypatch):
    import part_ev_shower_grammar.features as module
    from part_ev_shower_grammar.oracle import inside_outside
    h=GrammarHead();h.output.weight.data.normal_(std=.02);oracle=deepcopy(h)
    tree=pack([build_reference([[1,0,0,2],[1,.1,0,2],[1,-.1,0,2]],[1,1,1])])
    H=torch.randn(1,3,128,requires_grad=True);z=torch.randn(1,128,requires_grad=True)
    y=h(H,z,tree);y.square().sum().backward();g=H.grad.clone();zg=z.grad.clone()
    H.grad=None;z.grad=None;monkeypatch.setattr(module,'infer',inside_outside)
    target=oracle(H,z,tree);target.square().sum().backward()
    torch.testing.assert_close(y,target,rtol=2e-4,atol=2e-5)
    torch.testing.assert_close(g,H.grad,rtol=2e-4,atol=2e-5);torch.testing.assert_close(zg,z.grad,rtol=2e-4,atol=2e-5)
    for p,q in zip(h.parameters(),oracle.parameters()):torch.testing.assert_close(p.grad,q.grad,rtol=3e-4,atol=3e-5)


def test_no_implicit_backend():
    from part_ev_shower_grammar.backend import ACTIVE_BACKEND
    token=ACTIVE_BACKEND.set(None)
    try:
        with pytest.raises(ValueError,match='backend'):build_model()
    finally:ACTIVE_BACKEND.reset(token)


@pytest.mark.parametrize('n,brute',[(2,True),(3,False)])
def test_complete_head_against_independent_node_pools_and_marginal_readout(n,brute):
    from part_ev_shower_grammar.oracle import oracle_head
    torch.manual_seed(23);head=GrammarHead()
    with torch.no_grad():head.output.weight.normal_(std=.02)
    other=deepcopy(head);tree=pack([build_reference([[1.,.1*i,0.,2.] for i in range(n)],[1]*n)])
    H=torch.randn(1,n,128,requires_grad=True);z=torch.randn(1,128,requires_grad=True)
    a=head(H,z,tree);a.square().sum().backward();hg=H.grad.clone();zg=z.grad.clone();H.grad=None;z.grad=None
    b=oracle_head(other,H,z,tree,brute=brute);b.square().sum().backward()
    torch.testing.assert_close(a,b,rtol=3e-4,atol=1e-4)
    torch.testing.assert_close(hg,H.grad,rtol=1e-3,atol=2e-4);torch.testing.assert_close(zg,z.grad,rtol=1e-3,atol=2e-4)
    for p,q in zip(head.parameters(),other.parameters()):torch.testing.assert_close(p.grad,q.grad,rtol=1e-3,atol=2e-4)


def test_padding_nan_exclusion_gradients_and_logZ_not_readout():
    from part_ev_shower_grammar.inference import infer
    head=GrammarHead()
    with torch.no_grad():head.output.weight.normal_(std=.02)
    tree=pack([build_reference([[1.,.1*i,0.,2.] for i in range(5)],[1,0,1,0,1])])
    H=torch.randn(1,5,128,requires_grad=True);z=torch.randn(1,128)
    junk=H.detach().clone();junk[:,[1,3]]=float('nan');junk.requires_grad_()
    a=head(H,z,tree);b=head(junk,z,tree);b.sum().backward()
    torch.testing.assert_close(a,b);assert torch.isfinite(junk.grad).all() and junk.grad[:,[1,3]].eq(0).all()
    head.inference=lambda U,G,E,p:infer(U+11,G+5,E-7,p)
    c=head(H,z,tree);torch.testing.assert_close(a,c,rtol=3e-4,atol=1e-4)
