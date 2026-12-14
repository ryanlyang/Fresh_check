"""Actual CPU backward with empty Python context; never an A100/NCCL claim."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context as EmptyContext
from copy import deepcopy
import pytest
import torch
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_relational_template import observations as O
from part_ev_relational_template.verification import activate
from part_ev_relational_template_sporc.context import Context
from part_ev_relational_template_sporc import precision as P

torch.set_num_threads(2)


@pytest.fixture(scope='module')
def empty_context_audit():
    c=Context();device=torch.device('cpu');base,model,opt,scaler=c.runtime.fresh('candidate',device,1,trim=False)
    activate(base);initial=deepcopy(base.state_dict());rng=capture_rank_state(base)
    xs,y=c.runtime.tensors(c.runtime.fixed_batch(2,65),device)
    hooks={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
    original=torch.autograd.backward
    # Clear only Python ContextVars. Execute the real autograd graph and real
    # dispatch observers on CPU; this is not simulated two-GPU evidence.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.autograd,'backward',lambda *a,**kw:EmptyContext().run(original,*a,**kw))
        observed=c.runtime.step(base,model,opt,scaler,xs,y,0,1,audit=True,amp=False)
    assert hooks=={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
    gradients={n:p.grad.detach().clone() for n,p in base.named_parameters()}
    final_rng=capture_rank_state(base)
    expected,reference,reference_opt,reference_scaler=c.runtime.fresh('candidate',device,1,trim=False)
    expected.load_state_dict(initial);restore_rank_state(expected,rng)
    control=c.runtime.step(expected,reference,reference_opt,reference_scaler,xs,y,0,1,audit=False,amp=False)
    assert control['loss']==observed['loss']
    for name,p in expected.named_parameters():torch.testing.assert_close(p.grad,gradients[name],rtol=0,atol=0)
    c.restart.compare(base.state_dict(),expected.state_dict(),exact=True)
    c.restart.compare(opt.state_dict(),reference_opt.state_dict(),exact=True)
    c.restart.compare(scaler.state_dict(),reference_scaler.state_dict(),exact=True)
    c.restart.compare(final_rng,capture_rank_state(expected),exact=True)
    c.model.assert_clear(base);c.model.assert_clear(expected)
    assert O.PRECISION.get() is None and O.PHASE.get()=='forward'
    return observed['precision']


def test_actual_autograd_nodes_supply_backward_phase_and_recompute_retains_sensitive_observer(empty_context_audit):
    row=empty_context_audit;P.validate(row,'torch.float32',candidate=True,backward=True)
    assert row['kernels']['backward'] and row['kernels']['recompute']
    assert P.RECOMPUTE<=set(row['sensitive']['recompute'])
    assert row['native_largest']['backward']['provenance']=='native_logits_ancestor'
    assert row['largest']['backward']['elements']>1


@pytest.mark.parametrize('fault',['no_backward','mislabelled_backward','no_recompute_kernels','no_recompute_sensitive'])
def test_missing_worker_evidence_still_blocks(empty_context_audit,fault):
    row=deepcopy(empty_context_audit)
    if fault=='no_backward':row['kernels'].pop('backward')
    if fault=='mislabelled_backward':row['kernels']['forward'].update(row['kernels'].pop('backward'))
    if fault=='no_recompute_kernels':row['kernels'].pop('recompute')
    if fault=='no_recompute_sensitive':row['sensitive'].pop('recompute')
    with pytest.raises(ValueError):P.validate(row,'torch.float32',candidate=True,backward=True)


@pytest.mark.parametrize('raises',[False,True])
def test_checkpoint_observer_is_captured_before_real_thread_hop_and_restored_on_exit(raises):
    recorder={};token=O.PRECISION.set(recorder)
    try:scope=O.recomputation()
    finally:O.PRECISION.reset(token)
    def worker():
        assert O.PRECISION.get() is None and O.PHASE.get()=='forward'
        try:
            with scope:
                assert O.PRECISION.get() is recorder and O.PHASE.get()=='recompute'
                O.typed('solver',torch.ones(3))
                if raises:raise RuntimeError('labelled observer exception')
        finally:assert O.PRECISION.get() is None and O.PHASE.get()=='forward'
    with ThreadPoolExecutor(max_workers=1) as executor:
        future=executor.submit(worker)
        if raises:
            with pytest.raises(RuntimeError,match='labelled observer exception'):future.result()
        else:future.result()
    assert recorder['sensitive']['recompute']['solver']=={'torch.float32'}
    assert O.PRECISION.get() is None and O.PHASE.get()=='forward'


def test_nested_checkpoint_observers_preserve_the_captured_recorder_without_health_duplication():
    recorder={};token=O.PRECISION.set(recorder)
    try:outer=O.recomputation()
    finally:O.PRECISION.reset(token)
    health={};token=O.RECORD.set(health)
    try:
        with outer:
            nested=O.recomputation()
            with nested:
                O.typed('solver',torch.ones(2));O.observe('forbidden_duplicate',value=torch.ones(2))
            assert O.PRECISION.get() is recorder and O.PHASE.get()=='recompute'
    finally:O.RECORD.reset(token)
    assert health=={} and O.PRECISION.get() is None and O.PHASE.get()=='forward'
