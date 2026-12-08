from types import SimpleNamespace
import pytest
import torch
from part_ev_shower_grammar import benchmark as B,protocol as P,runtime as R,diagnostics as D


def test_measured_windows_include_fetch_transfer_and_updates(monkeypatch):
    clock=[0.]
    class Stream:
        def __next__(self):clock[0]+=1.;return object()
    opt=SimpleNamespace(step_counter=0);scaler=SimpleNamespace(get_scale=lambda:128.)
    monkeypatch.setattr(B.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(R,'stopped',lambda:False);monkeypatch.setattr(R,'synchronize',lambda *a:None)
    monkeypatch.setattr(R,'tensors',lambda *a:([],torch.zeros(512,dtype=torch.long)))
    monkeypatch.setattr(B,'batch_fingerprint',lambda b:'a'*64)
    monkeypatch.setattr(D,'memory',lambda:{'fixture':True});monkeypatch.setattr(R,'log',lambda *a,**kw:None)
    def step(*a,**kw):
        clock[0]+=2.;opt.step_counter=(opt.step_counter+1)%6
        return dict(loss=2.,skipped=0,scale=128.,learning_rate=.001,lookahead=opt.step_counter,
            gradient_norm=1.,precision={'observed':True},diagnostics={'geometry':{'packing_seconds':.01}})
    monkeypatch.setattr(R,'step',step)
    row=B.timed_training(None,opt,scaler,Stream(),torch.device('cpu'),warmup=1,steps=3,windows=[2,1])
    assert row['seconds']==9. and [w['seconds'] for w in row['windows']]==[6.,3.]
    assert row['first_fetch_seconds']==1. and len(row['attempts'])==3 and len(row['warmup_history'])==1
    assert row['geometry_samples']==[dict(attempt=i,packing_seconds=.01) for i in range(1,5)]


def test_deadline_does_not_publish_complete_evidence(monkeypatch,tmp_path):
    spec=dict(content_hash='a'*64,science_sha256='b'*64,source_sha256='c'*64,
        data_contents_sha256='d'*64,environment={})
    launch=dict(content_hash='e'*64)
    monkeypatch.setattr(B.V,'math_checks',lambda *a:(_ for _ in ()).throw(TimeoutError('probe deadline')))
    monkeypatch.setattr(R,'DEADLINE',float('inf'))
    with pytest.raises(TimeoutError):B.run(tmp_path,spec,launch,torch.device('cpu'),{})
    raw=P.checked(tmp_path/'benchmark.json')
    assert raw['complete'] is False and 'deadline' in raw['error']


def test_active_profile_contains_solver_and_exclusion_scopes():
    torch.set_num_threads(2)
    row=D.profile(torch.device('cpu'))
    assert row['passed'] and (D.REQUIRED_SCOPES-{'grammar.geometry_d2h'})<=set(row['stages'])
    assert row['visible_forward_backward_flops']>0
    assert 'not total model FLOPs' in row['note']


def test_metric_memory_is_measured_in_separate_cpu_process(monkeypatch):
    monkeypatch.setattr(R,'stopped',lambda:False)
    row=B.metric_probe(events=1000)
    assert row['passed'] and row['events']==1000 and row['isolated_cpu_process'] is True
    assert 'no_independent_test_access' in row['fixture']


@pytest.fixture(scope='module',autouse=True)
def explicit_local_diagnostic_backend():
    from part_ev_shower_grammar.backend import ACTIVE_BACKEND,OracleBackend
    token=ACTIVE_BACKEND.set(OracleBackend())
    yield
    ACTIVE_BACKEND.reset(token)
