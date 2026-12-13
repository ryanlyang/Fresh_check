from copy import deepcopy
import types
import pytest
import torch
from part_ev_relational_template import verification as V,runtime as R,precision,health
from part_ev_relational_template.model import build_model,head_key,inventory
from part_ev_relational_template.head import RelationalTemplateHead
from part_ev_relational_template.observations import collect,raw_capture

torch.set_num_threads(2)

def test_counts_native_order_initialization_and_isolated_rng():
    native=build_model('control');rng=torch.get_rng_state().clone()
    candidate=build_model()
    assert torch.equal(rng,torch.get_rng_state())
    assert sum(p.numel() for p in candidate.parameters())==2358233
    assert sum(p.numel() for n,p in candidate.named_parameters() if head_key(n))==30771
    assert len([n for n,_ in candidate.named_parameters() if head_key(n)])==24
    assert [(n,list(p.shape)) for n,p in native.named_parameters()]==[(n,list(p.shape)) for n,p in candidate.named_parameters() if not head_key(n)]
    for n,p in native.state_dict().items():assert torch.equal(p,candidate.state_dict()[n])
    assert len(inventory(candidate))==309
    for atoms in candidate.mod.relational_template.atoms.detach().double():torch.testing.assert_close(atoms@atoms.T,torch.eye(8,dtype=torch.float64),rtol=1e-6,atol=1e-6)

def test_native_typed_identity_gradients_and_rng():assert V.identity(torch.device('cpu'))['passed']
def test_independent_active_whole_model_finite_program_gradients():assert V.active(torch.device('cpu'))['gradient_tensors']==309
def test_failures_precede_backward_and_optimizer():assert V.failures(torch.device('cpu'))['rejected_cases']==10
def test_two_graphs_checkpoint_rng_native_call_count_and_boundary_lifetimes():assert V.execution(torch.device('cpu'))['passed']
def test_actual_native_scaler_overflow_preserves_ranger():assert V.overflow(torch.device('cpu'))['optimizer_exact']

def test_actual_forward_backward_recompute_precision_and_tamper_rejection():
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(4,3),torch.device('cpu'))
    result=R.step(model,opt,scaler,xs,y,0,audit=True,amp=False)
    row=result['precision'];assert row['passed']
    names=[r['name'] for r in inventory(model)]
    for fault in ('forward64','solver32','recompute64','recompute_missing','output','gemms','broadcast'):
        bad=deepcopy(row)
        if fault=='forward64':bad['sensitive']['forward']['quadratic']=['torch.float32']
        if fault=='solver32':bad['sensitive']['forward']['solver']=['torch.float64']
        if fault=='recompute64':bad['sensitive']['recompute']['quadratic']=['torch.float32']
        if fault=='recompute_missing':bad['sensitive'].pop('recompute')
        if fault=='output':bad['observed_activations']['forward']['mod.relational_template.output']='torch.float16'
        if fault=='gemms':bad['kernels'].pop('backward')
        if fault=='broadcast':bad['largest']['forward']['elements']=512*10*128*128*9*9
        with pytest.raises(ValueError):precision.validate(bad,'torch.float32',candidate=True,backward=True)
    health.validate(result['diagnostics'])

def test_zero_gate_opens_after_ranger_without_detached_solve():
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False);xs,y=R.tensors(R.fixed_batch(10,7),torch.device('cpu'))
    head=model.mod.relational_template
    R.step(model,opt,scaler,xs,y,0,amp=False)
    assert head.output.weight.grad.count_nonzero() and not head.edge_logits.grad.count_nonzero()
    for i in range(1,4):R.step(model,opt,scaler,xs,y,i,amp=False)
    assert head.edge_logits.grad.count_nonzero() and head.target_logits.grad.count_nonzero() and head.source_score.weight.grad.count_nonzero()

def test_post_trim_feature_state_mask_alignment_and_native_rng():
    model=build_model(trim=True).train();seen=[];calls=[];trim_rng=[]
    trim=model.mod.trimmer;native=deepcopy(trim)
    def trimmed(_m,_a,result):seen.append(tuple(v.detach().clone() if isinstance(v,torch.Tensor) else v for v in result));trim_rng.append(torch.get_rng_state().clone())
    def head_input(_m,args):calls.append((args[2].detach().clone(),args[3].detach().clone()))
    a=trim.register_forward_hook(trimmed);b=model.mod.relational_template.register_forward_pre_hook(head_input)
    try:
        for i in range(8):
            xs,_=R.tensors(R.fixed_batch(2,17),torch.device('cpu'));xs[3][0,0,7:]=False
            R.seed_everything(921+i);expected=native(xs[1],xs[2],xs[3],None);rng=torch.get_rng_state().clone()
            R.seed_everything(921+i)
            with torch.no_grad():model(*xs)
            for got,want in zip(seen[-1],expected):
                if isinstance(got,torch.Tensor):assert torch.equal(got,want)
            assert torch.equal(calls[-1][0],expected[0].transpose(1,2))
            assert torch.equal(calls[-1][1],expected[2][:,0].bool())
            assert torch.equal(trim_rng[-1],rng)
            assert trim._counter==native._counter
    finally:a.remove();b.remove()

@pytest.mark.parametrize('boundary',['native','head','outer','readout','recompute'])
def test_exception_cleanup_does_not_poison_next_graph(boundary):
    from unittest.mock import patch
    from part_ev_relational_template import matching as matching
    from part_ev_relational_template.observations import PHASE
    m=build_model(trim=False);V.activate(m);xs,y=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    def fail(*_):raise RuntimeError('injected exact boundary')
    if boundary=='outer':context=patch.object(matching,'_outer',side_effect=fail)
    elif boundary=='readout':context=patch.object(m.mod.relational_template,'_readout',side_effect=fail)
    else:
        module=m.mod.embed if boundary=='native' else m.mod.relational_template
        if boundary=='recompute':
            module=m.mod.relational_template.score_hidden
            def fail_recompute(*_):
                if PHASE.get()=='recompute':fail()
            handle=module.register_forward_pre_hook(fail_recompute)
        else:handle=module.register_forward_pre_hook(fail)
        from contextlib import nullcontext
        context=nullcontext()
    try:
        with context,pytest.raises(RuntimeError,match='injected exact boundary'):
            output=m(*xs);F=torch.nn.functional;F.cross_entropy(output,y).backward()
    finally:
        if 'handle' in locals():handle.remove()
    assert m._state_pair_cache.stem is None
    assert torch.isfinite(m(*xs)).all()
