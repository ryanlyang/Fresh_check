import copy
import math
import pytest
import torch
from part_ev_depth_routing import verification as V,runtime as R,observations as O
from part_ev_depth_routing.model import build_model,inventory,deployment
from part_ev_depth_routing.routing import DepthRouting,native_change
from part_ev_depth_routing.precision import audit_precision,precision_ok
from part_ev_depth_routing.restart import compare

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def test_count_order_rng_and_original_state():
    torch.manual_seed(101);a=build_model('control',trim=False);rng=torch.get_rng_state()
    torch.manual_seed(101);b=build_model(trim=False)
    assert torch.equal(torch.get_rng_state(),rng)
    assert sum(p.numel() for p in b.parameters())==2501270
    assert sum(p.numel() for n,p in b.named_parameters() if 'depth_routing' in n)==173808
    assert list(a.state_dict())==[n for n in b.state_dict() if 'depth_routing' not in n]
    for n,t in a.state_dict().items():compare(b.state_dict()[n],t,exact=True)
    assert len(inventory(b))==len(list(b.named_parameters(remove_duplicate=False)))
    assert deployment('routing')['whole_model']

def test_independent_oracles_and_cast_endpoint_history():
    assert V.oracle(torch.device('cpu'))['gradients']
    assert V.history(torch.device('cpu'))['actual_cast_input']

def test_zero_outputs_native_calls_rng_bn_and_gradients():
    assert V.initial_identity(torch.device('cpu'),0,1)['native_gradients']

def test_nonzero_full_model_against_independent_router_integration():
    assert V.active_parity('routing',torch.device('cpu'),0,1)['dense_active_reference']
    assert V.source_trace(torch.device('cpu'),0,1)['direct_copy_excluded']

@pytest.mark.parametrize('n',[1,2,3,17,65,97,128])
def test_masks_all_shapes_two_forwards_cache_clear_and_backward(n):
    model=build_model(trim=False).eval();V.activate(model)
    values,_=R.tensors(R.fixed_batch(2,n),torch.device('cpu'))
    if n>1:values[3][1,0,1:]=False
    a=model(*values);b=model(*values)
    assert a.shape==(2,10) and a.isfinite().all()
    assert model._state_pair_cache.stem is None
    assert model.mod.pair_embed._trimmed_mask is None
    (a.square().mean()+b.square().mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert all(b.attn.attention._relation_stem is None for b in model.mod.blocks)
    assert not any(k in vars(model.mod.depth_routing) for k in ('history','bank','last_delta','last_probabilities'))

def test_checkpoint_active_gradients_native_storage_and_schedule():
    fast=build_model(trim=False).train();V.activate(fast);slow=copy.deepcopy(fast)
    slow.mod.routing_checkpointed=False
    calls=[];handles=[]
    for i,c in enumerate(fast.mod.depth_routing.consumers):
        handles.append(c.register_forward_pre_hook(lambda _m,args,i=i:calls.append((i+3,len(args)-3))))
    snapshots={}
    for i,b in enumerate(fast.mod.blocks):
        def pre(_m,args,i=i):snapshots[i]=(args[0],args[0].detach().clone())
        def post(*_,i=i):assert torch.equal(*snapshots[i])
        handles.extend((b.register_forward_pre_hook(pre),b.register_forward_hook(post)))
    values,_=R.tensors(R.fixed_batch(2,65),torch.device('cpu'));rows=[]
    for m in (slow,fast):
        R.seed_everything(173);y=m(*values);y.square().mean().backward()
        rows.append((y,{n:p.grad for n,p in m.named_parameters()}))
    V.close(rows[1][0],rows[0][0])
    for n,p in rows[0][1].items():V.close(rows[1][1][n],p,gradient=True)
    assert calls[:6]==[(3,2),(4,2),(5,4),(6,4),(7,6),(8,6)]
    for h in handles:h.remove()

def test_new_parameter_learning_uses_full_ranger():
    *_,row=V.learning('routing',torch.device('cpu'),0,1)
    assert row['successful_updates']==16 and all(v>0 for v in row['changes'].values())

def test_fp32_audit_all_sites_native_hidden_dtype_and_strict_export():
    m=build_model(trim=False).eval();values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with audit_precision(m,expected_dtype=torch.float32) as row:y=m(*values)
    assert precision_ok(row,'torch.float32',candidate=True)
    assert row['hidden_dtype_pairs']==[['torch.float32','torch.float32']]*6
    other=build_model(trim=False).eval();other.load_state_dict(m.state_dict(),strict=True)
    torch.testing.assert_close(other(*values),y)
    with pytest.raises(RuntimeError):build_model('control').load_state_dict(m.state_dict(),strict=True)
    forged=copy.deepcopy(row);forged['observed_activations']['mod.depth_routing.consumers.0.output']='torch.float16'
    assert not precision_ok(forged,'torch.float32',candidate=True)

def test_exception_cleanup_permutation_and_event_isolation():
    m=build_model(trim=False).eval();V.activate(m)
    values,_=R.tensors(R.fixed_batch(3,7),torch.device('cpu'))
    h=m.mod.depth_routing.source.register_forward_pre_hook(lambda *_:(_ for _ in ()).throw(ValueError('fixture')))
    with pytest.raises(ValueError,match='fixture'):m(*values)
    h.remove();assert m._state_pair_cache.stem is None
    with torch.no_grad():
        y=m(*values);perm=torch.tensor([4,1,6,0,3,2,5])
        V.close(m(*(v[:,:,perm] for v in values)),y)
        V.close(m(*(v[:1] for v in values)),y[:1])

def test_nan_padding_sanitized_before_delta_norm_and_projections():
    r=DepthRouting().double();valid=torch.tensor([[1,0]],dtype=torch.bool)
    a=torch.randn(2,1,128,dtype=torch.float64,requires_grad=True);b=a+1
    aa=a.masked_fill(~valid.T[...,None],torch.nan);bb=b.masked_fill(~valid.T[...,None],torch.inf)
    d=native_change(aa,bb,valid)
    assert d.isfinite().all() and d[~valid].count_nonzero()==0
    bad=d.masked_fill(~valid[...,None],torch.nan)
    k,v,ok=r.source(bad,valid);assert ok
    h=a.transpose(0,1).masked_fill(~valid[...,None],torch.nan)
    out,ok=r.consumers[0](h,valid,r.identities,k,v)
    assert ok and out[valid].isfinite().all() and torch.isnan(out[~valid]).all()

def test_current_and_source_conditioning_null_and_diagnostics_restore():
    m=build_model(trim=False).eval();V.activate(m)
    values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with torch.no_grad(),O.collect() as stats:y=m(*values)
    assert set(stats)=={f'group_{i}' for i in range(1,4)}|{f'site_{i}' for i in range(3,9)}
    for k,v in stats.items():
        if k.startswith('site_'):
            assert torch.tensor(v['probabilities']).shape[0]==4
    with torch.no_grad(),O.intervene('null'):changed=m(*values)
    assert (changed-y).abs().max()>0
    from part_ev_depth_routing.diagnostics import sample
    state=copy.deepcopy(m.state_dict());row=sample(m,torch.device('cpu'))
    assert len(row['summary'])==9 and len(row['interventions'])==5
    compare(m.state_dict(),state,exact=True)
    V.close(m(*values),y)

@pytest.mark.parametrize('groups',[1,2,3])
def test_null_half_prior_signed_raw_values_and_head_specific_mixtures(groups):
    router=DepthRouting().double();c=router.consumers[2*groups-2]
    with torch.no_grad():
        router.source.key.weight.zero_();router.source.value.weight.copy_(torch.eye(128,dtype=torch.float64))
        c.query.weight.zero_();c.output.weight.copy_(torch.eye(128,dtype=torch.float64))
        # This is a FP64 analytic fixture. Refill after .double(): production
        # priors were intentionally constructed in FP32, so their promoted
        # rounded log(J) is not an exact mathematical half-null reference.
        c.priors.fill_(-math.log(groups))
    h=torch.zeros(1,2,128,dtype=torch.float64);valid=torch.ones(1,2,dtype=torch.bool)
    deltas=[torch.full_like(h,-float(g+1)) for g in range(groups)]
    entries=[router.source(d,valid)[:2] for d in deltas]
    flat=[t for e in entries for t in e]
    out,ok,weights,_=c.details(h,valid,router.identities,*flat)
    torch.testing.assert_close(weights[...,0],torch.full_like(weights[...,0],.5),rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(out,sum(deltas)/(2*groups),rtol=1e-12,atol=1e-12)
    with torch.no_grad():c.priors.fill_(-10000)
    assert c(h,valid,router.identities,*flat)[0].count_nonzero()==0
    with torch.no_grad():
        for a in range(4):c.priors[a,a%groups]=10000
    out,ok=c(h,valid,router.identities,*flat)
    wanted=torch.cat([deltas[a%groups][...,a*32:(a+1)*32] for a in range(4)],-1)
    torch.testing.assert_close(out,wanted,rtol=0,atol=0)
    assert ok
