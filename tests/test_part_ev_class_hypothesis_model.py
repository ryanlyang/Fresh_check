import copy
import pytest
import torch
from torch import nn
from part_ev_class_hypothesis import verification as V,runtime as R
from part_ev_class_hypothesis.model import build_model,head_key,inventory
from part_ev_class_hypothesis.pooling import PairSource,pool,dense_oracle
from part_ev_class_hypothesis.decoder import HypothesisHead
from part_ev_class_hypothesis.precision import audit_precision,precision_ok
from part_ev_fullscale.checkpoint import capture_rank_state

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def test_independent_fp64_oracles_and_gradients():
    assert V.oracle(torch.device('cpu'))['gradients']

def test_inventory_rng_exact_init_and_native_calls_gradients():
    torch.manual_seed(101);a=build_model('control',trim=False);rng=torch.get_rng_state()
    torch.manual_seed(101);b=build_model(trim=False)
    assert torch.equal(rng,torch.get_rng_state())
    assert sum(p.numel() for p in b.parameters())==2826662
    assert sum(p.numel() for n,p in b.named_parameters() if head_key(n))==499200
    assert list(a.state_dict())==[n for n in b.state_dict() if not head_key(n)]
    assert len(inventory(b))==len(list(b.named_parameters(remove_duplicate=False)))
    proof=V.initial_identity(torch.device('cpu'))
    assert proof['base_state_initial_exact'] and proof['post_forward_state']['batchnorm_errors']

def test_active_dense_full_model_and_correction_sources():
    assert V.active_parity('hypothesis',torch.device('cpu'))['source_gradients']
    assert V.source_identity(torch.device('cpu'))['independent_native_observation']

@pytest.mark.parametrize('n',[1,2,3,17,65,97,128])
def test_masks_shapes_caches_two_forwards_and_backward(n):
    model=build_model(trim=False).eval();V.activate(model)
    values,_=R.tensors(R.fixed_batch(2,n),torch.device('cpu'))
    if n>1:values[3][1,0,1:]=False
    first=model(*values);second=model(*values)
    assert first.shape==(2,10) and first.isfinite().all()
    assert model._state_pair_cache.stem is None
    (first.square().mean()+second.square().mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.attn.attention._relation_stem is None for b in model.mod.blocks)

def test_exception_cleanup_and_empty_input_rejection():
    model=build_model(trim=False).eval();values,_=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    handle=model.mod.class_hypothesis.stages[0].register_forward_pre_hook(
        lambda *_:(_ for _ in ()).throw(ValueError('fixture')))
    with pytest.raises(ValueError,match='fixture'):model(*values)
    handle.remove();assert model._state_pair_cache.stem is None
    assert model(*values).isfinite().all()
    values[3][0]=False
    with pytest.raises(ValueError,match='Every jet'):model(*values)

def test_particle_class_permutations_and_event_isolation():
    model=build_model(trim=False).eval();V.activate(model)
    values,_=R.tensors(R.fixed_batch(3,7),torch.device('cpu'))
    perm=torch.tensor([4,1,6,0,3,2,5]);classes=torch.tensor([2,1,0,4,3,5,7,6,9,8])
    with torch.no_grad():
        expected=model(*values)
        V.close(model(*(v[:,:,perm] for v in values)),expected)
        V.close(model(*(v[:1] for v in values)),expected[:1])
        model.mod.class_hypothesis.class_embedding.copy_(model.mod.class_hypothesis.class_embedding[classes])
        model.mod.fc[0].weight.copy_(model.mod.fc[0].weight[classes])
        model.mod.fc[0].bias.copy_(model.mod.fc[0].bias[classes])
        V.close(model(*values),expected[:,classes])

def test_checkpoint_gradient_equivalence_crosses_chunk_boundary():
    model=build_model(trim=False).eval();V.activate(model)
    other=copy.deepcopy(model);other.mod.hypothesis_checkpointed=False
    values,_=R.tensors(R.fixed_batch(2,65),torch.device('cpu'));results=[]
    for m in (model,other):
        out=m(*values);out.square().mean().backward()
        results.append((out,{n:p.grad for n,p in m.named_parameters()}))
    V.close(results[0][0],results[1][0])
    for n,p in results[0][1].items():V.close(p,results[1][1][n],gradient=True)

def test_pair_masks_tiny_mass_no_cancellation_and_nan_padding():
    torch.manual_seed(6);valid=torch.tensor([[1,1,0],[1,0,0]],dtype=torch.bool)
    pair=torch.randn(2,3,3,64,dtype=torch.float64)
    p=torch.randn(2,3,32,dtype=torch.float64);q=p.roll(1,-1).clone()
    pair[~(valid[:,:,None]&valid[:,None,:])]=torch.nan;p[~valid]=torch.nan;q[~valid]=torch.inf
    source=PairSource(pair,p,q,valid)
    edge=torch.randn(32,64,dtype=torch.float64)/8;value=torch.randn(32,32,dtype=torch.float64)/8
    a=torch.zeros(2,10,8,3,dtype=torch.float64);b=a.clone();a[...,0]=1;b[...,0]=1
    b[0,:,:,1]=1e-18;b[0,:,:,0]=1-1e-18
    g,z,ok=pool(source,a,b,edge,value,chunk=1,checkpointed=False)
    assert ok and torch.equal(z[0],torch.full_like(z[0],1e-18)) and torch.equal(z[1],torch.zeros_like(z[1]))
    expected=dense_oracle(source,a,b,edge,value)
    for x,y in zip((g,z),expected):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
    assert not g[1].count_nonzero() and g.isfinite().all()
    p[0,0,0]=torch.inf
    assert not pool(source,a,b,edge,value,checkpointed=False)[2]

def test_singleton_node_correction_not_disabled_and_fp32_audit():
    model=build_model(trim=False).eval();V.activate(model)
    values,_=R.tensors(R.fixed_batch(2,1),torch.device('cpu'))
    with torch.no_grad(),audit_precision(model,expected_dtype=torch.float32) as audit:
        _,details=model.mod.forward_details(values[1],values[2],values[3])
    assert not details[6].count_nonzero() and not details[7].count_nonzero()
    assert details[8].abs().max()>0
    assert precision_ok(audit,'torch.float32',candidate=True)

def test_zero_output_only_and_strict_whole_checkpoint():
    model=build_model(trim=False)
    zeros=[n for n,p in model.named_parameters() if head_key(n) and p.ndim>=2 and not p.count_nonzero()]
    assert zeros==['mod.class_hypothesis.score_output.weight']
    state=model.state_dict();del state['mod.class_hypothesis.class_embedding']
    with pytest.raises(RuntimeError):model.load_state_dict(state,strict=True)

def test_scorer_layout_centering_fp64_independent_formula():
    head=HypothesisHead().double()
    with torch.no_grad():head.score_output.weight.normal_(std=.02)
    z=torch.randn(2,128,dtype=torch.float64);u=torch.randn(2,10,2,128,dtype=torch.float64)
    g=torch.randn(2,10,8,32,dtype=torch.float64);mass=torch.rand(2,10,8,dtype=torch.float64)
    rows=[]
    for event in range(2):
        cls=[]
        for c in range(10):
            features=torch.cat([z[event],u[event,c,0],u[event,c,1],u[event,c,0]*u[event,c,1],
                torch.cat([g[event,c,h] for h in range(8)]),mass[event,c]])
            hidden=torch.nn.functional.gelu(torch.mv(head.hidden.weight,features)+head.hidden.bias)
            cls.append((head.score_output.weight[0]*hidden).sum())
        row=torch.stack(cls);rows.append(row-row.mean())
    torch.testing.assert_close(head.score(z,u,g,mass),torch.stack(rows),rtol=1e-9,atol=1e-10)

def test_detached_periodic_observation_does_not_change_forward_gradient_or_rng():
    from part_ev_class_hypothesis.observations import collect
    from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
    from part_ev_class_hypothesis.restart import compare
    model=build_model(trim=False).eval();V.activate(model)
    values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'));saved=capture_rank_state(model)
    outputs=[]
    for enabled in (False,True):
        model.zero_grad(set_to_none=True);restore_rank_state(model,saved)
        with collect(enabled) as summary:pred=model(*values)
        pred.square().mean().backward()
        outputs.append((pred.detach(),{n:p.grad.detach().clone() for n,p in model.named_parameters()},capture_rank_state(model)))
    assert summary['mass_mean']>0 and summary['correction_rms']>0
    compare(outputs[0][0],outputs[1][0],exact=True);compare(outputs[0][1],outputs[1][1],exact=True)
    compare(outputs[0][2],outputs[1][2],exact=True)
