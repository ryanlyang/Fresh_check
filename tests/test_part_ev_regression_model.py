import copy
import pytest
import torch
from part_ev_regression import verification as V,runtime as R
from part_ev_regression.model import build_model,inventory,head_key
from part_ev_regression.precision import audit_precision,validate
from part_ev_fullscale.checkpoint import seed_everything

torch.set_num_threads(2)

def test_native_identity_and_ordered_inventory():
    seed_everything(101);a=build_model('control',trim=False)
    seed_everything(101);b=build_model(trim=False)
    assert sum(p.numel() for p in b.parameters())==2425610
    native=[r['name'] for r in inventory(a)]
    candidate=[r['name'] for r in inventory(b)]
    assert native==[n for n in candidate if not head_key(n)]
    assert len([n for n in candidate if head_key(n)])==28
    assert V.identity(torch.device('cpu'))['passed']

def test_active_model_general_refit_gradient_oracle():
    assert V.active_parity(torch.device('cpu'))['independent_deleted_solves']

@pytest.mark.parametrize('n',[1,2,17,65,97,128])
def test_shapes_two_forwards_masks_exception_and_cache(n):
    seed_everything(101);model=build_model(trim=False).eval();V.activate(model)
    xs,_=R.tensors(R.fixed_batch(2,n),torch.device('cpu'))
    if n>2:xs[3][1,0,1::2]=False
    a=model(*xs);b=model(*xs)
    assert a.shape==(2,10) and bool(a.isfinite().all())
    (a.square().mean()+b.square().mean()).backward()
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.parameters())
    assert model._state_pair_cache.stem is None
    assert all(block.attn._bias is None and block.attn.attention._relation_stem is None for block in model.mod.blocks)
    marker=model.mod.adaptive_regression.after6.register_forward_pre_hook(
        lambda *_:(_ for _ in ()).throw(ValueError('injected stage failure')))
    with pytest.raises(ValueError,match='injected'):model(*xs)
    marker.remove();assert model._state_pair_cache.stem is None
    assert bool(model(*xs).isfinite().all())

def test_one_native_call_per_component_and_particle_symmetry():
    seed_everything(101);model=build_model(trim=False).eval();V.activate(model)
    xs,_=R.tensors(R.fixed_batch(3,7),torch.device('cpu'));counts={};handles=[]
    modules={'trim':model.mod.trimmer,'embed':model.mod.embed,'pairs':model.mod.pair_embed,'classifier':model.mod.fc}
    modules.update({f'block{i}':b for i,b in enumerate(model.mod.blocks)})
    modules.update({f'class{i}':b for i,b in enumerate(model.mod.cls_blocks)})
    modules.update({f'mha{i}':b.attn.attention.reference for i,b in enumerate(model.mod.blocks)})
    for name,module in modules.items():
        def count(_m,_a,_v,name=name):counts[name]=counts.get(name,0)+1
        handles.append(module.register_forward_hook(count))
    with torch.no_grad():expected=model(*xs)
    for handle in handles:handle.remove()
    assert counts=={name:1 for name in modules}
    order=torch.tensor([3,0,6,2,4,1,5])
    with torch.no_grad():
        torch.testing.assert_close(model(*(x[:,:,order] for x in xs)),expected,rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(model(*(x[:1] for x in xs)),expected[:1],rtol=2e-4,atol=2e-5)

def test_fp32_precision_trace_and_zero_output_no_bypass():
    seed_everything(101);model=build_model(trim=False).train()
    xs,_=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    with audit_precision(model,expected_dtype=torch.float32) as evidence:
        model(*xs).square().mean().backward()
    validate(evidence,'torch.float32',candidate=True)
    registered={n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))}
    assert set(evidence['observed_activations'])==registered
    for stage in model.mod.adaptive_regression.values():
        assert bool(stage.output.weight.grad.abs().max()>0)
        assert stage.key_hidden.weight.grad is not None


@pytest.mark.parametrize('arm',['control','regression'])
def test_audited_training_observes_native_functional_out_projections(arm):
    model,opt,scaler=R.fresh(arm,torch.device('cpu'),trim=False)
    values,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    row=R.step(model,opt,scaler,values,y,0,audit=True,amp=False)['precision']
    registered={n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))}
    assert set(row['observed_activations'])==registered
    functional={n for n in registered if n.endswith('.out_proj')}
    assert len(functional)==10 and functional<=set(row['observed_activations'])


@pytest.mark.parametrize('arm',['control','regression'])
def test_validation_precision_inventory_observes_actual_native_functional_path(arm):
    model=build_model(arm,trim=False).eval()
    values,_=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    with torch.no_grad(),audit_precision(model,expected_dtype=torch.float32) as row:model(*values)
    registered={n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d))}
    assert set(row['observed_activations'])==registered

def test_failed_factorization_cannot_hide_behind_native_logits(monkeypatch):
    seed_everything(101);model,opt,scaler=R.fresh('regression',torch.device('cpu'),trim=False)
    values,y=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    original=torch.linalg.cholesky_ex
    def failed(*args,**kwargs):
        l,info=original(*args,**kwargs);return l,torch.ones_like(info)
    monkeypatch.setattr(torch.linalg,'cholesky_ex',failed)
    before=[p.detach().clone() for p in model.parameters()]
    with pytest.raises(FloatingPointError,match='solver health'):R.step(model,opt,scaler,values,y,0,amp=False)
    assert opt.step_counter==0
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))

@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual CUDA FP16 required')
def test_actual_amp_native_and_active_oracles():
    assert V.identity(torch.device('cuda'),amp=True)['passed']
    assert V.active_parity(torch.device('cuda'),amp=True)['passed']
