"""CPU logic/negative controls only; actual AMP/SyncBN collection is on SPORC."""
import copy
import json
from datetime import timedelta
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
from part_ev_modes_isolation import engine as E
from part_ev_modes import runtime as R,verification as V,restart as S
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def run(**kwargs):
    return E.experiment(R,V,S,torch.device('cpu'),0,1,capture=capture_rank_state,
        restore=restore_rank_state,precision=model_precision,**kwargs)


def test_real_four_way_head_derivatives_and_common_gradient_replay():
    row=run();assert row['complete'] and row['optimizer_steps']==0 and not row['authorizes_training']
    assert row['variants']==dict(A=['production',True],B=['production',False],C=['oracle',True],D=['oracle',False])
    for label,metadata in row['variant_metadata'].items():
        assert metadata['state_branches']==8 and metadata['native_bn_and_dropout_training']
        assert metadata['checkpointed_branches']==(8 if label in ('A','C') else 0)
    assert len(row['restorations'])==16
    for trials in row['matrix'].values():
        assert len(trials)==2
        for c in trials:assert c['features']['within_bounds'] and c['gradients']['within_bounds'] and c['rng_exact']
    for mode,head in row['head_only'].items():
        assert head['features']['within_bounds'] and head['gradients']['within_bounds']
        assert set(head['gradients']['tensors'])=={'z','prototypes','class_bias','raw_scale'}
        assert head['warmups_per_head']==1 and head['measured_repeats']==2
        if mode=='fp64':assert head['gradients']['tensors']['z']['rtol']==V.PARITY['math_rtol']
    replay=row['common_gradient'];assert replay['upstream_exact'] and replay['shape']==[4,128]
    for c in replay['comparisons']:
        assert c['gradients']['within_bounds'] and c['other_buffers_exact']
        assert all(not n.startswith('mod.fc.') for n in c['gradients']['tensors'])
    assert len(json.dumps(row,allow_nan=False))<32*2**20
    json.dumps(E.concise(row),allow_nan=False)


def test_head_fault_localizes_to_head_and_does_not_contaminate_identical_gradient_replay(monkeypatch):
    original=V.OracleHead.forward
    def wrong(self,z):
        value=original(self,z);delta=torch.zeros_like(value);delta[:,0]=.1;return value+delta
    monkeypatch.setattr(V.OracleHead,'forward',wrong)
    row=run()
    assert row['complete'] and not row['matrix']['head_checkpointed'][0]['features']['within_bounds']
    assert row['matrix']['head_checkpointed'][0]['first_out_of_bound_feature']=='logits'
    assert row['matrix']['checkpoint_production'][0]['gradients']['within_bounds']
    assert row['common_gradient']['comparisons'][0]['gradients']['within_bounds']
    assert not row['head_only']['incoming']['gradients']['within_bounds']
    # Supplemental FP64 math checks the independent scalar function directly;
    # the actual OracleHead adapter intentionally only runs in FP32.
    assert row['head_only']['fp64']['gradients']['within_bounds']
    assert not row['authorizes_training'] and not row['changes_tolerances']


def test_checkpoint_only_fault_also_affects_common_gradient_replay(monkeypatch):
    from part_ev_state_speed.model import FastStateMessage
    original=FastStateMessage.forward
    def wrong(self,*args,**kwargs):
        value=original(self,*args,**kwargs)
        return value if self.training else value+.1
    monkeypatch.setattr(FastStateMessage,'forward',wrong)
    row=run()
    assert not row['matrix']['checkpoint_production'][0]['gradients']['within_bounds']
    assert row['matrix']['head_checkpointed'][0]['gradients']['within_bounds']
    assert not row['common_gradient']['comparisons'][0]['gradients']['within_bounds']


def test_probe_restores_and_removes_all_hooks_after_structural_failure(monkeypatch):
    fresh=R.fresh;models=[]
    def wrapped(*args,**kwargs):
        result=fresh(*args,**kwargs);models.append(result[0]);return result
    monkeypatch.setattr(R,'fresh',wrapped)
    original=E.observe
    from contextlib import contextmanager
    @contextmanager
    def broken(base,**kwargs):
        with original(base,**kwargs):raise RuntimeError('fixture forward failure')
        yield
    monkeypatch.setattr(E,'observe',broken)
    with pytest.raises(RuntimeError,match='fixture'):run()
    base=models[0]
    assert not base.mod.fc._forward_pre_hooks and not base.mod.blocks[-1]._forward_hooks
    assert all(p.grad is None for p in base.parameters())


def test_extra_trace_is_explicit_and_not_mixed_with_low_instrumentation():
    row=run(traced=True)
    assert row['traced'] and row['matrix']['checkpoint_production'][0]['first_out_of_bound_feature'] is None
    features=row['matrix']['head_checkpointed'][0]['features']['tensors']
    assert {'embedding','pair_bias','z','H1','H8','class_0','class_1'}<=set(features)


def test_query_chunk_boundary_fixture_collects_all_paths_with_unchanged_bounds():
    row=run(particles=65)
    assert row['complete'] and row['particles']==65
    assert row['variant_metadata']['A']['query_chunks']==[64]*8
    for comparisons in row['matrix'].values():
        assert len(comparisons)==2
        for c in comparisons:
            assert c['gradients']['complete_keys']
            assert all(r['finite'] and r['rtol']==V.PARITY['gradient_rtol']
                for r in c['gradients']['tensors'].values())


@pytest.mark.parametrize('actual',[torch.ones(2),torch.ones(3),torch.ones(2,dtype=torch.float64),
    torch.tensor([float('nan'),0.]),torch.tensor([float('inf'),0.]),None])
def test_numeric_mismatches_are_reported_not_approved(actual):
    row=E.error(actual,torch.zeros(2),rtol=1e-5,atol=1e-6)
    assert not row['within_bounds'];json.dumps(row,allow_nan=False)


def test_stop_prevents_collecting_false_complete_report():
    def stop():raise TimeoutError('fixture stop')
    with pytest.raises(TimeoutError,match='fixture'):run(stop=stop)


def isolation_worker(rank,init_path,output):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=Path(init_path).as_uri(),timeout=timedelta(seconds=90))
    original=R.fresh
    def fixture(arm,device,world,**kwargs):
        assert world==1 and kwargs.pop('training_world')==2
        return original(arm,device,1,**kwargs)
    R.fresh=fixture
    try:
        row=E.experiment(R,V,S,torch.device('cpu'),rank,2,capture=capture_rank_state,
            restore=restore_rank_state,precision=model_precision)
        assert row['local_events']==2 and row['common_gradient']['upstream_exact']
        (Path(output)/f'rank_{rank}.json').write_text(json.dumps(E.concise(row)))
        # A local post-backward validation error, not a failed SyncBN forward,
        # must be propagated before either rank advances to the next trial.
        for fail_at in (10,29):  # post-backward validation, then head-only work
            calls=0
            def faulty_capture(model):
                nonlocal calls
                calls+=1
                if rank==0 and calls==fail_at:raise ValueError('rank0 capture fixture')
                return capture_rank_state(model)
            rejected=False
            try:E.experiment(R,V,S,torch.device('cpu'),rank,2,capture=faulty_capture,
                restore=restore_rank_state,precision=model_precision)
            except RuntimeError:rejected=True
            assert R.gather(rejected,2)==[True,True]
    finally:R.fresh=original;dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),reason='Gloo unavailable')
def test_real_two_process_collection_and_coordinated_validation_failure(tmp_path):
    torch.multiprocessing.spawn(isolation_worker,args=(str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    for rank in (0,1):assert json.loads((tmp_path/f'rank_{rank}.json').read_text())['complete']
