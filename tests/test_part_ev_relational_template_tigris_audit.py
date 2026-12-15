"""Native full-model allocation/gradient regressions; actual GH200 is pending."""
from contextlib import contextmanager
from copy import deepcopy
import pytest
import torch
from part_ev_relational_template import runtime as R,precision as P,shape_audit as A,restart as S
from part_ev_relational_template.verification import activate
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state

torch.set_num_threads(2)


@pytest.fixture(scope='module')
def trace():
    d=torch.device('cpu');model,opt,scaler=R.fresh('candidate',d,trim=False);activate(model)
    xs,y=R.tensors(R.fixed_batch(2,128),d);before=deepcopy(model.state_dict());rng=capture_rank_state(model)
    row=R.step(model,opt,scaler,xs,y,0,amp=False,audit=True)
    grads={n:p.grad.clone() for n,p in model.named_parameters()};after=capture_rank_state(model)
    reference,_,_=R.fresh('candidate',d,trim=False);reference.load_state_dict(before);restore_rank_state(reference,rng)
    reference.train();loss=torch.nn.functional.cross_entropy(reference(*xs).float(),y);loss.backward()
    assert float(loss.detach())==row['loss']
    for name,p in reference.named_parameters():torch.testing.assert_close(p.grad,grads[name],rtol=0,atol=0)
    S.compare(capture_rank_state(reference),after,exact=True)
    return row['precision']


def test_native_backbone_is_separate_from_unchanged_relational_head_bound(trace):
    P.validate(trace,'torch.float32',candidate=True,backward=True)
    assert trace['native_largest']['forward']['elements']==A.native_bound(2,128)==4194304
    assert trace['native_largest']['backward']['provenance']=='native_logits_ancestor'
    assert max(w['elements'] for w in trace['largest'].values())<=262144
    assert 'gradient_buckets' not in trace and 'gradient_storage' not in trace


@pytest.mark.parametrize('candidate',[True,False])
@pytest.mark.parametrize('field',['gradient_buckets','gradient_storage'])
def test_single_gpu_rejects_ddp_allowances_for_both_timing_arms(trace,candidate,field):
    row=deepcopy(trace);row['candidate']=candidate;row[field]={}
    with pytest.raises(ValueError,match='no DDP bucket'):
        P.validate(row,'torch.float32',candidate=candidate,backward=True)


def test_actual_autograd_nodes_recover_backward_when_context_phase_is_lost(monkeypatch):
    @contextmanager
    def lost_phase():
        token=P.PHASE.set('forward')
        try:yield
        finally:P.PHASE.reset(token)
    monkeypatch.setattr(R,'backward_phase',lost_phase)
    device=torch.device('cpu');model,opt,scaler=R.fresh('candidate',device,trim=False);activate(model)
    xs,y=R.tensors(R.fixed_batch(2,7),device)
    row=R.step(model,opt,scaler,xs,y,0,amp=False,audit=True)
    P.validate(row['precision'],'torch.float32',candidate=True,backward=True)
    assert row['precision']['kernels']['backward'] and row['precision']['kernels']['recompute']


@pytest.mark.parametrize('fault',['policy','geometry','owner','ancestor','native_bound','whole','phase','head','bucket'])
def test_forged_provenance_and_oversized_head_remain_rejected(trace,fault):
    row=deepcopy(trace);w=row['native_largest']['forward']
    if fault=='policy':row.pop('shape_accounting')
    elif fault=='geometry':row['native_shapes']=[[2,65]]
    elif fault=='owner':w['module']='mod.relational_template'
    elif fault=='ancestor':w['provenance']='native_logits_ancestor'
    elif fault=='native_bound':w.update(shape=[2,129,128,128],elements=2*129*128*128)
    elif fault=='whole':row['whole_model_largest']['forward']['elements']+=1
    elif fault=='phase':row['whole_model_largest'].pop('backward')
    elif fault=='head':row['largest']['forward']=dict(elements=2*128*128*128,shape=[2,128,128,128],operator='aten.zeros.default',dtype='torch.float32')
    elif fault=='bucket':
        row['gradient_storage']={'backward':{'aten.zeros.default:999999999':1}}
        row['whole_model_largest']['backward']=dict(elements=999999999,shape=[999999999],operator='aten.zeros.default',dtype='torch.float32')
    with pytest.raises(ValueError):P.validate(row,'torch.float32',candidate=True,backward=True)
