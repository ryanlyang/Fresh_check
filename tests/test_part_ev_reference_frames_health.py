from copy import deepcopy
import pytest
import torch
from part_ev_reference_frames import engine as E,protocol as P,restart as S,runtime as R
from part_ev_reference_frames.observations import empty_counts,add_counts,count_scope,counts_from


def population(jets,unsupported=0):return dict(empty_counts(),jets=jets,unsupported=unsupported)


def test_production_cumulative_health_checks_both_populations_and_retains_cursors(tmp_path):
    state=E.initial_state();state.update(step=20000,physical_train=population(20000*512))
    before=deepcopy(state)
    E.enforce_health(tmp_path,state,validation=population(1280000,1280))
    assert state==before and not (tmp_path/'health_failure.json').exists()
    with pytest.raises(ValueError,match='0.1%'):E.enforce_health(tmp_path,state,validation=population(1280000,1281))
    assert state==before
    marker=P.checked(tmp_path/'health_failure.json')
    assert marker['requires_new_review'] and marker['validation']['unsupported']==1281
    assert marker['attempted_step']==20000


def test_complete_checkpoint_health_counts_must_match_consumed_cursors():
    model,opt,scaler=R.fresh('frames',torch.device('cpu'),trim=False)
    authority=dict(production_sha256='a'*64);state=E.initial_state()
    generator=torch.Generator().manual_seed(101)
    row=S.snapshot(model,opt,scaler,state,authority,loader_generators={k:generator.get_state() for k in ('train','val')})
    assert S.validate_payload(row,model,authority)
    for name in ('physical_train','physical_validation'):
        bad=deepcopy(row);bad['state'][name]['jets']=512
        with pytest.raises(ValueError,match='consumed cursors'):S.validate_payload(bad,model,authority)
    bad=deepcopy(row);del bad['state']['physical_train']['unsupported']
    with pytest.raises(ValueError):S.validate_payload(bad,model,authority)


def test_counters_are_strict_and_context_local():
    for invalid in ({},dict(empty_counts(),jets=True),dict(empty_counts(),jets=3,unsupported=4),dict(empty_counts(),unknown=0)):
        with pytest.raises(ValueError):add_counts(empty_counts(),invalid)
    with count_scope() as values:
        assert counts_from(values,3,candidate=False)==population(3)
        with pytest.raises(ValueError):counts_from(values,3)
    with count_scope() as values:assert not values


def test_health_review_marker_blocks_training_before_any_constructor(tmp_path,monkeypatch):
    run=P.run_directory(tmp_path);P.write(run/'health_failure.json',{})
    monkeypatch.setattr(R,'fresh',lambda *a,**k:pytest.fail('Must not resume unreviewed physics failure'))
    with pytest.raises(ValueError,match='data/physics review'):E.train(tmp_path,dict(content_hash='a'*64),torch.device('cpu'))
