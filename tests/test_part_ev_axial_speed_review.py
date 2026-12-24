from copy import deepcopy
import pytest
import torch
from part_ev_axial_speed import worker as W,protocol as P,policy as K,proofs as V
from part_ev_measurement_axial_sporc.context import context

def test_loss_trajectory_bounds_remain_distinct_from_exact_clocks():
    c=context();reference=[dict(attempt=1,loss=2.,skipped=0,scale=65536.,lookahead=1)]
    actual=deepcopy(reference);actual[0]['loss']+=1e-5
    V.compare_history(actual,reference,c)
    actual[0]['lookahead']=2
    with pytest.raises(ValueError,match='clock'):V.compare_history(actual,reference,c)
    actual=deepcopy(reference);actual[0]['loss']+=1e-2
    with pytest.raises(ValueError,match='loss'):V.compare_history(actual,reference,c)

@pytest.fixture
def minimal_review(tmp_path,monkeypatch):
    c=context();health=W.health_probe(c,torch.device('cpu'))
    request={'content_hash':'request','source_sha256':'source','base_job':'22252922'}
    gpu={'total_memory':40*2**30,'cuda_rng_state_bytes':16}
    monkeypatch.setattr(P,'load',lambda *a:(request,{},None,{'runtime':{'gpu':gpu},'models':{'candidate':{'initial_parameter_sha256':'initial'}}}))
    monkeypatch.setattr(P,'tensor_load',lambda output,ref:health if ref=='health' else {})
    monkeypatch.setattr(V,'validate_math',lambda *a:{'passed':True})
    report=dict(schema=K.SCHEMA,request_sha256='request',source_sha256='source',base_job='22252922',
        world_size=2,gpu=gpu,complete=True,authorizes_training=False,math={'raw':'math'},initial_parameter_sha256='initial',
        health=['health','health'],qualification=[])
    return c,tmp_path,report,health

def test_saved_green_flags_cannot_replace_missing_raw_numerical_cases(minimal_review):
    c,out,report,_=minimal_review;report.update(diagnostic_passed=True,review={'passed':True})
    with pytest.raises(ValueError,match='Missing numerical'):W.review_raw(out,report,c)

def test_reviewer_reconstructs_health_truth_table_and_hardware_identity(minimal_review):
    c,out,report,health=minimal_review
    health['cases'][0]['actual']=False
    with pytest.raises(ValueError,match='truth-table'):W.review_raw(out,report,c)
    report['gpu']=dict(report['gpu'],total_memory=80*2**30)
    with pytest.raises(ValueError,match='hardware'):W.review_raw(out,report,c)

def test_changed_checkpoint_program_cannot_keep_original_policy_identity(monkeypatch):
    monkeypatch.setitem(K.MODES,'stage_only',(False,False))
    with pytest.raises(ValueError,match='policy'):K.require_policy()
