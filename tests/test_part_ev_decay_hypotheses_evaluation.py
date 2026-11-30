import numpy as np
import pytest
import torch
from part_ev_decay_hypotheses.evaluation import event_slices,sliced_accuracy
from part_ev_decay_hypotheses.metrics import classification_metrics
from part_ev_decay_hypotheses import runtime as R

def test_frozen_slices_cover_boundaries_keep_all_classes_and_no_silent_filter():
    labels=np.array([0,1,2,3,4,5]);logits=np.eye(10)[labels]
    row=sliced_accuracy(logits,labels,np.array([0,499,500,650,1000,1200]),np.array([1,15,16,32,96,128]))
    for bins in row['slices'].values():
        assert sum(b['events'] for b in bins)==6
        assert all(b['accuracy']==1 for b in bins if b['events'])
        assert all(len(b['confusion_counts'])==10 for b in bins)
    with pytest.raises(ValueError):sliced_accuracy(logits,labels,np.ones(6),np.array([0,1,2,3,4,5]))
    values,_=R.tensors(R.fixed_batch(4,7),torch.device('cpu'))
    pt,count=event_slices(values)
    assert pt.shape==(4,) and np.array_equal(count,np.full(4,7))

def test_signal_threshold_uncertainty_not_confused_with_counting_interval():
    labels=np.arange(100)%10;logits=np.eye(10)[labels]*10
    result=classification_metrics(logits,labels,rejection=True)
    for signal,targets in result['qcd_rejection'].items():
        for point in targets.values():
            assert point['qcd_accepted']==0 and point['rejection'] is None
            assert 'rejection_signal_threshold_interval_95' in point
            assert 'rejection_counting_interval_95' in point

