"""Real CPU native/head graphs and deliberate oversized-head allocations."""
from copy import deepcopy
import types
import pytest
import torch
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_relational_template.verification import activate
from part_ev_relational_template_sporc.context import Context
from part_ev_relational_template_sporc import precision as P
from part_ev_relational_template_sporc import shape_audit as A
from part_ev_relational_template.observations import PHASE

torch.set_num_threads(2)


@pytest.fixture(scope='module')
def long_audit():
    ctx=Context();d=torch.device('cpu');base,model,opt,scaler=ctx.runtime.fresh('candidate',d,1,trim=False)
    activate(base);xs,y=ctx.runtime.tensors(ctx.runtime.fixed_batch(2,128),d)
    state=deepcopy(base.state_dict());rng=capture_rank_state(base)
    before={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
    row=ctx.runtime.step(base,model,opt,scaler,xs,y,0,1,audit=True,amp=False)
    gradients={n:p.grad.detach().clone() for n,p in base.named_parameters()}
    buffers={n:v.detach().clone() for n,v in base.named_buffers()}
    expected_rng=capture_rank_state(base)
    assert before=={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
    # Same unmodified graph without the observer: all native/new derivatives,
    # state buffers and RNG must be identical. No optimizer comparison shortcut.
    reference=ctx.model.build_model(trim=False);reference.load_state_dict(state);reference.train()
    restore_rank_state(reference,rng)
    output=reference(*xs);loss=torch.nn.functional.cross_entropy(output.float(),y);loss.backward()
    assert float(loss)==row['loss']
    for name,p in reference.named_parameters():torch.testing.assert_close(p.grad,gradients[name],rtol=0,atol=0)
    for name,v in reference.named_buffers():torch.testing.assert_close(v,buffers[name],rtol=0,atol=0)
    from part_ev_relational_template.restart import compare
    compare(capture_rank_state(reference),expected_rng,exact=True)
    ctx.model.assert_clear(base);ctx.model.assert_clear(reference)
    return row['precision']


def test_full_length_native_maps_and_backward_are_separate_from_the_strict_head_guard(long_audit):
    row=long_audit;P.validate(row,'torch.float32',candidate=True,backward=True)
    assert row['native_shapes']==[[2,128]]
    assert row['native_largest']['forward']['shape']==[2,128,128,128]
    assert row['native_largest']['backward']['provenance']=='native_logits_ancestor'
    assert row['native_largest']['forward']['elements']==A.native_bound(2,128)==4194304
    assert row['whole_model_largest']['forward']['elements']==4194304
    assert all(w['elements']<=262144 for w in row['largest'].values())


@pytest.mark.parametrize('phase',['forward','backward','recompute'])
def test_same_sized_tensor_in_the_head_is_still_rejected_and_hooks_are_cleaned(phase):
    ctx=Context();d=torch.device('cpu');base,model,opt,scaler=ctx.runtime.fresh('candidate',d,1,trim=False)
    activate(base);head=base.mod.relational_template
    def allocate(*_):torch.zeros(2,128,65,65)
    if phase=='forward':handle=head.register_forward_pre_hook(allocate)
    elif phase=='backward':handle=head.output.weight.register_hook(allocate)
    else:
        original=head._readout
        def readout(self,*args):
            if PHASE.get()=='recompute':allocate()
            return original(*args)
        head._readout=types.MethodType(readout,head)
    before={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
    xs,y=ctx.runtime.tensors(ctx.runtime.fixed_batch(2,65),d)
    try:
        with pytest.raises(ValueError,match='Forbidden replicated'):
            ctx.runtime.step(base,model,opt,scaler,xs,y,0,1,audit=True,amp=False)
        assert opt.step_counter==0  # Audit failure cannot reach optimizer.step.
        assert before=={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
        ctx.model.assert_clear(base)
    finally:
        if phase!='recompute':handle.remove()


@pytest.mark.parametrize('fault',['policy','geometry','owner','ancestor','bound','whole','missing_phase'])
def test_native_and_whole_model_records_cannot_be_forged_to_bypass_the_guard(long_audit,fault):
    row=deepcopy(long_audit);w=row['native_largest']['forward']
    if fault=='policy':row.pop('shape_accounting')
    if fault=='geometry':row['native_shapes']=[[2,65]]
    if fault=='owner':w['module']='mod.relational_template'
    if fault=='ancestor':w['provenance']='native_logits_ancestor'
    if fault=='bound':w.update(elements=2*129*128*128,shape=[2,129,128,128])
    if fault=='whole':row['whole_model_largest']['forward']['elements']+=1
    if fault=='missing_phase':row['whole_model_largest'].pop('backward')
    with pytest.raises(ValueError):P.validate(row,'torch.float32',candidate=True,backward=True)


def test_python_autograd_nodes_are_owned_by_the_actual_native_graph():
    # SyncBatchNorm uses a Python autograd.Function on CUDA. This local identity
    # fixture verifies Python-node ownership, not distributed normalization.
    class NativeBoundary(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return x
        @staticmethod
        def backward(ctx,gradient):
            torch.zeros(2,128,65,65)
            return gradient
    ctx=Context();d=torch.device('cpu');base,model,opt,scaler=ctx.runtime.fresh('candidate',d,1,trim=False)
    handle=base.mod.fc.register_forward_hook(lambda _m,_a,out:NativeBoundary.apply(out))
    try:
        xs,y=ctx.runtime.tensors(ctx.runtime.fixed_batch(2,65),d)
        row=ctx.runtime.step(base,model,opt,scaler,xs,y,0,1,audit=True,amp=False)['precision']
        assert row['native_largest']['backward']['node']=='NativeBoundaryBackward'
        assert row['native_largest']['backward']['provenance']=='native_logits_ancestor'
    finally:handle.remove()


def test_missing_autograd_provenance_api_fails_instead_of_allowing_by_size(monkeypatch):
    base=Context().model.build_model(trim=False)
    monkeypatch.setattr(torch._C,'_current_autograd_node',None)
    with pytest.raises(ValueError,match='provenance support'):
        with P.audit_precision(base,expected_dtype=torch.float32):pass
