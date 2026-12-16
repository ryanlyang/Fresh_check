"""Inherited substantive baseline checks, applied to the independent stem variant."""
import numpy as np
import pytest
from part_ev_fullscale.metrics import calculate_metrics
from part_ev_particle_field_stem_classifier import engine as E,protocol as P
from part_ev_particle_field_stem_classifier.metrics import classification_metrics


def test_native_metric_and_tie_conventions_unchanged():
    labels=np.arange(1000,dtype=np.int64)%10
    logits=np.random.default_rng(18).standard_normal((1000,10),dtype=np.float32)
    native=calculate_metrics(logits,labels);current=classification_metrics(logits,labels,rejection=True)
    for key in ('accuracy','macro_auc_ovo','macro_auc_ovr','class_support','events'):assert current[key]==native[key]
    for name,targets in native['qcd_rejection'].items():
        for target,row in targets.items():
            assert all(current['qcd_rejection'][name][target][k]==v for k,v in row.items())
    assert sum(map(sum,current['confusion_counts']))==len(labels)
    assert np.isfinite(current['loss'])
    assert 'qcd_rejection' not in classification_metrics(logits,labels)


def test_zero_survivors_are_not_claimed_infinite_rejection():
    labels=np.arange(1000,dtype=np.int64)%10;logits=np.zeros((1000,10),dtype=np.float32)
    logits[np.arange(1000),labels]=10.
    result=classification_metrics(logits,labels,rejection=True)
    for rows in result['qcd_rejection'].values():
        for row in rows.values():
            assert row['qcd_accepted']==0 and row['rejection'] is None
            assert row['rejection_interval_95'][0]>1 and row['rejection_interval_95'][1] is None


def test_atomic_chunks_refuse_changed_identity_or_incomplete_population(tmp_path):
    a=np.zeros((10,10),dtype=np.float32);y=np.arange(10,dtype=np.int64)
    E.atomic_predictions(tmp_path/'file_00.npz',a,y)
    contract={'checkpoint_sha256':'a'*64};records=[{'num_entries':10,'name':'fixture'}]
    side=P.hashed(dict(contract=dict(contract,file=records[0]),sha256=P.sha(tmp_path/'file_00.npz'),events=10,logits_shape=[10,10],logits_dtype='float32',labels_dtype='int64'))
    P.write(tmp_path/'file_00.json',side)
    with pytest.raises(ValueError,match='complete balanced'):E.evaluation_metrics(tmp_path,records,contract)
    with pytest.raises(ValueError,match='identity changed'):E.evaluation_metrics(tmp_path,records,{'checkpoint_sha256':'b'*64})
    E.atomic_predictions(tmp_path/'file_00.npz',a+1,y)
    with pytest.raises(ValueError,match='identity changed'):E.evaluation_metrics(tmp_path,records,contract)


def test_isolated_reducer_rejects_incomplete_chunks_without_publishing_metrics(tmp_path):
    records=[dict(name='synthetic_validation_only',num_entries=10)]
    contract=dict(checkpoint_sha256='a'*64)
    E.atomic_predictions(tmp_path/'file_00.npz',np.zeros((10,10),np.float32),np.arange(10,dtype=np.int64))
    P.write(tmp_path/'file_00.json',P.hashed(dict(contract=dict(contract,file=records[0]),sha256=P.sha(tmp_path/'file_00.npz'),events=10,logits_shape=[10,10],logits_dtype='float32',labels_dtype='int64')))
    with pytest.raises(ValueError,match='complete balanced'):E.isolated_evaluation_metrics(tmp_path,records,contract)
    assert not (tmp_path/'metrics.json').exists()


@pytest.mark.parametrize('kind',['payload','sidecar'])
def test_prediction_write_failures_never_authenticate_partial_chunks(tmp_path,monkeypatch,kind):
    a=np.zeros((10,10),np.float32);y=np.arange(10,dtype=np.int64)
    path=tmp_path/'file_00.npz';contract=dict(checkpoint_sha256='a'*64);record=dict(name='synthetic_only',num_entries=10)
    if kind=='payload':
        monkeypatch.setattr(E.os,'replace',lambda *a,**kw:(_ for _ in ()).throw(OSError('prediction rename failure')))
        with pytest.raises(OSError):E.atomic_predictions(path,a,y)
        assert not path.exists() and not list(tmp_path.glob('*.tmp'))
    else:
        E.atomic_predictions(path,a,y)
        with pytest.raises(FileNotFoundError):E.read_chunk(tmp_path,0,record,contract)
        P.write(tmp_path/'file_00.json',P.hashed(dict(contract=dict(contract,file=record),sha256=P.sha(path),events=9,
            logits_shape=[10,10],logits_dtype='float32',labels_dtype='int64')))
        with pytest.raises(ValueError,match='identity'):E.read_chunk(tmp_path,0,record,contract)


def test_prediction_hard_kill_temporary_cleanup_preserves_unknown_and_committed_files(tmp_path):
    owned=tmp_path/'file_00.npz.abcdefgh.tmp';owned.write_bytes(b'owned incomplete writer')
    foreign=tmp_path/'file_00.user.tmp';foreign.write_bytes(b'preserve')
    future=tmp_path/'file_99.npz.abcdefgh.tmp';future.write_bytes(b'unknown index')
    committed=tmp_path/'file_00.npz';committed.write_bytes(b'committed payload')
    E.reclaim_prediction_temporaries(tmp_path)
    assert not owned.exists() and foreign.read_bytes()==b'preserve' and future.exists() and committed.exists()
