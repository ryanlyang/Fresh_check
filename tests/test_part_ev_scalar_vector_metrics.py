import numpy as np
import pytest
from part_ev_fullscale.metrics import calculate_metrics
from part_ev_scalar_vector import engine as E,protocol as P
from part_ev_scalar_vector.metrics import classification_metrics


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
    side=P.hashed(dict(contract=dict(contract,file=records[0]),sha256=P.sha(tmp_path/'file_00.npz')))
    P.write(tmp_path/'file_00.json',side)
    with pytest.raises(ValueError,match='complete balanced'):E.evaluation_metrics(tmp_path,records,contract)
    with pytest.raises(ValueError,match='identity changed'):E.evaluation_metrics(tmp_path,records,{'checkpoint_sha256':'b'*64})
    E.atomic_predictions(tmp_path/'file_00.npz',a+1,y)
    with pytest.raises(ValueError,match='identity changed'):E.evaluation_metrics(tmp_path,records,contract)


def test_isolated_reducer_rejects_incomplete_chunks_without_publishing_metrics(tmp_path):
    records=[dict(name='synthetic_validation_only',num_entries=10)]
    contract=dict(checkpoint_sha256='a'*64)
    E.atomic_predictions(tmp_path/'file_00.npz',np.zeros((10,10),np.float32),np.arange(10,dtype=np.int64))
    P.write(tmp_path/'file_00.json',P.hashed(dict(contract=dict(contract,file=records[0]),sha256=P.sha(tmp_path/'file_00.npz'))))
    with pytest.raises(ValueError,match='complete balanced'):E.isolated_evaluation_metrics(tmp_path,records,contract)
    assert not (tmp_path/'metrics.json').exists()
