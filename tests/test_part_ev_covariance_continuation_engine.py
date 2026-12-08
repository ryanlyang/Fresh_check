"""Executed CPU fixtures; no A100/SyncBN/real-ROOT admission is claimed."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
import torch
from part_ev_readouts_sporc.context import Context
from part_ev_covariance_continuation.engine import Experiment
from part_ev_covariance_continuation import protocol as P
from part_ev_covariance_continuation.trace import observe

torch.set_num_threads(1)


def make(tmp_path,*,mismatched_input=False):
    ctx=Context('covariance');R=ctx.runtime;calls=[]
    base,_,_,_=R.fresh('candidate',torch.device('cpu'),1)
    spec=dict(initial_parameter_sha256={'candidate':R.parameter_digest(base)})
    ctx.model.close(base);del base
    class Loader:
        def __init__(self):self.generator=torch.Generator().manual_seed(101);self.number=len(calls);calls.append(self)
        def __iter__(self):
            torch.randint(0,100,(1,),generator=self.generator)
            for i in range(16):
                raw=R.fixed_batch(4,7+i%3)
                if mismatched_input and self.number==1 and i>=3:
                    raw=deepcopy(raw)
                    raw[1]['_label_']=(raw[1]['_label_']+1)%10
                yield raw
    e=Experiment(ctx,spec,tmp_path,torch.device('cpu'),0,1,loader_factory=Loader,stop=lambda:None)
    return e,calls


@pytest.mark.parametrize('traced',(False,True))
def test_actual_full_model_rng_ranger_and_loader_continuations(traced,tmp_path):
    e,calls=make(tmp_path);phase=e.phase(traced)
    assert [v['trial'] for v in phase['trials']]==P.POLICY['trials']
    assert len(calls)==5 and e.live is None
    assert len(list(tmp_path.glob('*.pt')))==1 and (tmp_path/'probe_anchor.pt').stat().st_size<P.POLICY['checkpoint_budget_bytes']
    for ref in phase['trials']:
        row=P.checked(tmp_path/ref['file']);c=row['comparison']
        assert row['world_size']==1 and row['authorizes_training'] is False
        assert c['full_inspection_completed'] and c['input_hashes_all_equal']
        assert c['existing_local_continuation_rules_passed'],c
        assert c['full_state']['exact']
        if 'restoration' in row and row['restoration']:assert row['restoration']['exact_restore']
        if traced:
            assert len(c['traced'])==3
            assert all(v['actual_health_consistent'] and v['reference_health_consistent'] for v in c['traced'])
            assert all(v['threshold']['crossings']==0 for v in c['traced'])
    json.dumps(phase,allow_nan=False)


def test_exact_restore_corruption_is_still_a_hard_stop(tmp_path,monkeypatch):
    e,_=make(tmp_path);S=e.S;restore=S.restore;steps=[];step=e.R.step
    def corrupted(*a,**kw):
        state=restore(*a,**kw)
        with torch.no_grad():next(a[1].parameters()).view(-1)[0]+=1e-6
        return state
    def execute(*a,**kw):steps.append(True);return step(*a,**kw)
    monkeypatch.setattr(S,'restore',corrupted);monkeypatch.setattr(e.R,'step',execute)
    with pytest.raises(ValueError,match='Exact tensor'):e.phase(False)
    assert len(steps)==6 and e.live is None
    assert (tmp_path/'low_uninterrupted_rank_0.json').exists() and not (tmp_path/'report.json').exists()


def test_replayed_input_mismatch_reports_all_state_errors_instead_of_hiding_them(tmp_path):
    e,_=make(tmp_path,mismatched_input=True);result=e.phase(False)
    row=P.checked(tmp_path/result['trials'][1]['file']);c=row['comparison']
    assert row['restoration']['exact_restore']  # Serialization was not the issue.
    assert not c['input_hashes_all_equal'] and not c['existing_local_continuation_rules_passed']
    assert c['full_state']['changed_leaves']>1 and c['full_inspection_completed']
    assert any(v['key']=='input_sha256' for v in c['updates']['differences'])


def test_projection_hooks_are_per_instance_detached_and_exception_safe(tmp_path):
    e,_=make(tmp_path);e.fresh();base=e.live[0];head=base.mod.covariance
    before={n:len(m._forward_hooks) for n,m in base.named_modules()}
    try:
        with pytest.raises(RuntimeError,match='fixture'):
            with observe(base,True):
                assert 'project' in head.__dict__
                raise RuntimeError('fixture')
        assert 'project' not in head.__dict__
        assert before=={n:len(m._forward_hooks) for n,m in base.named_modules()}
        run=e.advance(1,traced=True);trace=run['traces'][0]
        assert trace['projection'].device.type=='cpu' and not trace['projection'].requires_grad
        assert set(trace)>=set(('projection','valid','native_logits','correction','logits','gradients'))
        assert trace['health_count_matches_projection']
        assert 'project' not in head.__dict__
    finally:e.close()


def test_stop_collects_no_false_trial_success_or_optimizer_work(tmp_path):
    e,_=make(tmp_path)
    def stop():raise TimeoutError('stop fixture')
    e.stop=stop
    with pytest.raises(TimeoutError,match='stop fixture'):e.phase(False)
    assert not list(tmp_path.glob('*.json')) and e.live is None


def test_hard_attempt_cap_stops_before_another_loader_batch_or_update(tmp_path):
    e,_=make(tmp_path);e.fresh();e.attempts=P.POLICY['maximum_optimizer_attempts_per_rank']
    try:
        with pytest.raises(ValueError,match='attempt budget'):e.advance(1)
        assert e.state['step']==0
    finally:e.close()


@pytest.mark.parametrize('traced',(False,True))
def test_retained_probe_is_unchanged_and_is_not_called_uninterrupted(tmp_path,traced):
    out=tmp_path/'diagnostic';out.mkdir();e,_=make(out)
    e.fresh();e.advance(3);saved=e.complete_snapshot();e.close()
    from part_ev_fullscale.checkpoint import atomic_torch_save
    parent=tmp_path/'retained.pt';atomic_torch_save(saved,parent);checksum=P.sha(parent)
    result=e.retained(parent,checksum,traced=traced)
    assert P.sha(parent)==checksum and not result['original_uninterrupted_trajectory_available']
    assert [r['trial'] for r in result['trials']]==['retained_reference','retained_repeat']
    assert all(P.checked(out/r['file'])['restoration']['exact_restore'] for r in result['trials'])
    if traced:assert all(len(P.checked(out/r['file'])['comparison']['traced'])==3 for r in result['trials'])
