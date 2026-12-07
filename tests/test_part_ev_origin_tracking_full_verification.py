"""Real CPU full-model/optimizer checks, not mocked continuation assertions."""
import pytest
import torch
from part_ev_origin_tracking import verification as V,restart as S,runtime as R,benchmark as B

torch.set_num_threads(1)


def test_complete_math_admission_on_cpu():
    row=V.math_checks(torch.device('cpu'))
    assert row['passed'] and len(row['cases'])==36
    assert row['maximum_geometry_error']<1e-9 and row['maximum_gradient_error']<1e-6


def test_actual_sixteen_updates_and_full_ranger_disk_continuation(tmp_path):
    model,opt,scaler,learning=V.learning(torch.device('cpu'))
    assert learning['successful_updates']==16
    evidence=S.probe(model,opt,scaler,torch.device('cpu'),tmp_path/'restart')
    assert evidence['passed'] and evidence['full_state']
    assert [t['trial'] for t in evidence['trials']]==['uninterrupted','repeat','disk','resumed']
    assert all(t['exact_restore'] and t.get('max_tolerance_ratio',0)<=1 for t in evidence['trials'])


def test_actual_validation_crash_and_finalization_transactions(tmp_path):
    row=B.transaction_probe(tmp_path)
    assert row['passed'] and row['completion_idempotent']
    assert len(row['validation_crash_points'])==5
