import pytest
import torch
from part_ev_class_hypothesis import benchmark as B,runtime as R

def test_finite_file_processing_and_prediction_io_match_actual_evaluator(tmp_path,monkeypatch):
    class Model(torch.nn.Module):
        def forward(self,*xs):return torch.zeros(len(xs[0]),10)
    record=dict(name='fixture.root',num_entries=100000)
    spec={'inventory':{'splits':{'val':{'files':[record]}}}}
    def loader(*a,**k):
        for start in range(0,100000,512):yield R.fixed_batch(min(512,100000-start),1)
    monkeypatch.setattr('part_ev_screen.data.finite_validation_loader',loader)
    monkeypatch.setattr(R,'stopped',lambda:False)
    row=B.prediction_probe(Model(),spec,tmp_path,'hypothesis',torch.device('cpu'))
    assert row['verified'] and row['events']==100000
    assert row['processing_seconds']>=row['first_fetch_seconds']>0
    assert row['file']==record and row['reader']=='native_finite_file_workers0'
    assert (tmp_path/'probes/hypothesis/io_predictions.npz').is_file()
    monkeypatch.setattr('part_ev_screen.data.finite_validation_loader',lambda *a,**k:[R.fixed_batch(8,1)])
    with pytest.raises(ValueError,match='100k'):B.prediction_probe(Model(),spec,tmp_path,'hypothesis',torch.device('cpu'))
