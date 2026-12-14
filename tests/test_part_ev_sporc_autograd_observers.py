"""Real CPU graphs and thread hops; no fabricated CUDA/NCCL admission."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context as EmptyContext
from copy import deepcopy
import importlib
import pytest
import torch
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state

torch.set_num_threads(2)


@pytest.fixture(scope='module',params=[(f,a) for f in ('scalar_vector','particle_field') for a in ('control','candidate')])
def audited(request):
    family,arm=request.param;c=importlib.import_module('part_ev_'+family+'_sporc.context').Context()
    P=c.precision;O=c.observations;device=torch.device('cpu')
    base,model,opt,scaler=c.runtime.fresh(arm,device,1,trim=False)
    initial=deepcopy(base.state_dict());rng=capture_rank_state(base)
    values,labels=c.runtime.tensors(c.source('fixtures').learning_batch(4,7),device)
    before={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
    backward=torch.autograd.backward
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.autograd,'backward',lambda *a,**kw:EmptyContext().run(backward,*a,**kw))
        row=c.runtime.step(base,model,opt,scaler,values,labels,0,1,audit=True,amp=False)
    assert before=={n:(len(m._forward_pre_hooks),len(m._forward_hooks)) for n,m in base.named_modules()}
    gradients={n:p.grad.detach().clone() for n,p in base.named_parameters()};final_rng=capture_rank_state(base)
    reference,wrapped,reference_opt,reference_scaler=c.runtime.fresh(arm,device,1,trim=False)
    reference.load_state_dict(initial);restore_rank_state(reference,rng)
    other=c.runtime.step(reference,wrapped,reference_opt,reference_scaler,values,labels,0,1,audit=False,amp=False)
    assert row['loss']==other['loss']
    for name,p in reference.named_parameters():torch.testing.assert_close(p.grad,gradients[name],rtol=0,atol=0)
    for observed,expected in ((base.state_dict(),reference.state_dict()),(opt.state_dict(),reference_opt.state_dict()),
        (scaler.state_dict(),reference_scaler.state_dict()),(final_rng,capture_rank_state(reference))):
        c.restart.compare(observed,expected,exact=True)
    assert O.PRECISION.get() is None and O.PHASE.get()=='forward'
    return family,arm,P,row['precision']


def test_actual_backward_and_sensitive_recompute_survive_empty_python_context(audited):
    family,arm,P,row=audited
    P.validate(row,'torch.float32',candidate=arm=='candidate',backward=True)
    assert row['kernels']['backward']
    if arm=='candidate':
        expected=(P.SENSITIVE-{'readout'}) if family=='scalar_vector' else P.RECOMPUTE
        assert row['kernels']['recompute'] and expected<=set(row['sensitive']['recompute'])


@pytest.mark.parametrize('fault',['missing_backward','mislabelled_backward','missing_recompute','missing_sensitive'])
def test_observer_correction_does_not_accept_missing_evidence(audited,fault):
    _,arm,P,original=audited
    if arm=='control' and fault in ('missing_recompute','missing_sensitive'):return
    row=deepcopy(original)
    if fault=='missing_backward':row['kernels'].pop('backward')
    if fault=='mislabelled_backward':row['kernels']['forward'].update(row['kernels'].pop('backward'))
    if fault=='missing_recompute':row['kernels'].pop('recompute')
    if fault=='missing_sensitive':row['sensitive'].pop('recompute')
    with pytest.raises(ValueError):P.validate(row,'torch.float32',candidate=arm=='candidate',backward=True)


@pytest.mark.parametrize('family',['scalar_vector','particle_field'])
@pytest.mark.parametrize('raises',[False,True])
def test_real_thread_restores_precision_and_phase_on_normal_and_exceptional_exit(family,raises):
    O=importlib.import_module('part_ev_'+family+'.observations');recorder={};token=O.PRECISION.set(recorder)
    try:scope=O.recomputation()
    finally:O.PRECISION.reset(token)
    def worker():
        assert O.PRECISION.get() is None and O.PHASE.get()=='forward'
        try:
            with scope:
                assert O.PRECISION.get() is recorder and O.PHASE.get()=='recompute'
                O.typed('test_operation',torch.ones(2))
                if raises:raise RuntimeError('labelled observer failure')
        finally:assert O.PRECISION.get() is None and O.PHASE.get()=='forward'
    with ThreadPoolExecutor(max_workers=1) as executor:
        future=executor.submit(worker)
        if raises:
            with pytest.raises(RuntimeError,match='labelled observer failure'):future.result()
        else:future.result()
    sensitive=recorder if family=='scalar_vector' else recorder['sensitive']
    assert sensitive['recompute']['test_operation']=={'torch.float32'}
    assert O.PRECISION.get() is None and O.PHASE.get()=='forward'


@pytest.mark.parametrize('package',['part_ev_scalar_vector','part_ev_particle_field','part_ev_particle_field_sporc'])
def test_missing_autograd_node_api_fails_closed(package,monkeypatch):
    P=importlib.import_module(package+'.precision');monkeypatch.setattr(torch._C,'_current_autograd_node',None)
    with pytest.raises(ValueError,match='autograd-node phase support'):
        with P.audit_precision(torch.nn.Linear(2,2),expected_dtype=torch.float32):pass


def test_particle_field_single_gpu_observer_uses_the_same_actual_phase_detection():
    from part_ev_particle_field import precision as P
    from part_ev_particle_field.model import build_model
    from part_ev_particle_field.runtime import fixed_batch,tensors
    base=build_model(trim=False).train();values,labels=tensors(fixed_batch(2,7),torch.device('cpu'))
    with P.audit_precision(base,expected_dtype=torch.float32) as row:
        loss=torch.nn.functional.cross_entropy(base(*values).float(),labels);EmptyContext().run(loss.backward)
    P.validate(row,'torch.float32',candidate=True,backward=True)
