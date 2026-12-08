from types import SimpleNamespace
import pytest
import torch
from part_ev_covariance import benchmark as B,protocol as P,runtime as R,diagnostics as D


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
            gradient_norm=1.,precision={'observed':True},diagnostics=[])
    monkeypatch.setattr(R,'step',step)
    row=B.timed_training(None,opt,scaler,Stream(),torch.device('cpu'),warmup=1,steps=3,windows=[2,1])
    assert row['seconds']==9. and [w['seconds'] for w in row['windows']]==[6.,3.]
    assert row['first_fetch_seconds']==1. and len(row['attempts'])==3 and len(row['warmup_history'])==1


def test_deadline_does_not_publish_complete_evidence(monkeypatch,tmp_path):
    spec=dict(content_hash='a'*64,science_sha256='b'*64,source_sha256='c'*64,
        data_contents_sha256='d'*64,environment={},input_quality_sha256='f'*64)
    launch=dict(content_hash='e'*64)
    monkeypatch.setattr(B.V,'math_checks',lambda *a:(_ for _ in ()).throw(TimeoutError('probe deadline')))
    monkeypatch.setattr(R,'DEADLINE',float('inf'))
    with pytest.raises(TimeoutError):B.run(tmp_path,spec,launch,torch.device('cpu'),{})
    raw=P.checked(tmp_path/'benchmark.json')
    assert raw['complete'] is False and 'deadline' in raw['error']


def test_active_profile_contains_moment_matrix_and_health_scopes():
    torch.set_num_threads(2)
    row=D.profile(torch.device('cpu'))
    assert row['passed'] and set(row['stages'])==D.REQUIRED_SCOPES
    assert row['visible_forward_backward_flops']>0
    assert 'not total-model FLOPs' in row['note']


def test_real_adversarial_stress_program_at_unit_size_without_claiming_full_gpu_capacity(monkeypatch):
    monkeypatch.setattr(R,'stopped',lambda:False)
    row=B.V.adversarial_stress(torch.device('cpu'),events=2,particles=64)
    assert row['passed'] and row['events']==2 and row['particles']==64
    assert [r['kind'] for r in row['cases']]==['rank_one','isotropic','constant','floor_dominated','maximal_trace']
    assert all(r['skipped']==0 and r['memory'] is None for r in row['cases'])
    assert row['cases'][2]['covariance_health']['active']==0


def test_metric_memory_is_measured_in_separate_cpu_process(monkeypatch):
    monkeypatch.setattr(R,'stopped',lambda:False)
    row=B.metric_probe(events=1000)
    assert row['passed'] and row['events']==1000 and row['isolated_cpu_process'] is True
    assert 'no_independent_test_access' in row['fixture']


def test_validation_crash_transactions_and_post_budget_publication(tmp_path):
    row=B.transaction_probe(tmp_path)
    assert row['validation_selection_transaction'] and row['completion_idempotent']
    assert len(row['validation_crash_points'])==5
    assert row['fixture']=='synthetic_transaction_metadata_not_training_results'


class TinyStreamModel(torch.nn.Module):
    """Unit-only model; exercises full optimizer/RNG/stream orchestration."""
    def __init__(self):
        super().__init__();self.mod=torch.nn.Linear(17,10);self.mod.use_amp=False
    def forward(self,points,features,vectors,mask):
        return torch.nn.functional.dropout(self.mod(features.mean(-1)),p=.1,training=self.training)


def test_real_stream_resume_orchestration_with_explicit_unit_loader(monkeypatch,tmp_path):
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_fullscale.optimizer import Ranger
    class Loader:
        def __init__(self):self.generator=torch.Generator().manual_seed(101)
        def __iter__(self):
            for i in range(12):yield R.fixed_batch(512,3+i%3)
    def fresh(*args,**kw):
        seed_everything(101);model=TinyStreamModel()
        return model,Ranger(model.parameters()),torch.amp.GradScaler('cpu',enabled=False)
    monkeypatch.setattr(R,'fresh',fresh);monkeypatch.setattr(B,'build_loader',lambda *a,**kw:(Loader(),None))
    monkeypatch.setattr(R,'stopped',lambda:False)
    row=B.stream_model_probe({'inventory':{'unit_fixture':True}},torch.device('cpu'),tmp_path)
    assert row['passed'] and row['updates']==3 and row['exact_restore']
    assert row['first_input_sha256']==row['reference_input_sha256']
    assert row.get('max_tolerance_ratio',0)<=1


def test_real_populated_io_probe_uses_worst_of_three_bounded_writes(monkeypatch,tmp_path):
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_fullscale.optimizer import Ranger
    seed_everything(101);model=TinyStreamModel();opt=Ranger(model.parameters())
    scaler=torch.amp.GradScaler('cpu',enabled=False)
    # Populate actual moments/Lookahead; this tiny unit model is not GPU evidence.
    values,y=R.tensors(R.fixed_batch(10,7),torch.device('cpu'))
    training=dict(warmup_history=[],attempts=[])
    for i in range(13):
        result=R.step(model,opt,scaler,values,y,i,amp=False)
        training['attempts'].append(result)
    monkeypatch.setattr(P,'load_launch',lambda *a:dict(unit_fixture=True))
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    loaders={s:SimpleNamespace(generator=torch.Generator().manual_seed(101)) for s in ('train','val')}
    result=B.checkpoint_probe(model,opt,scaler,training,loaders,tmp_path,torch.device('cpu'))
    assert result['exact_complete_roundtrip'] and len(result['restart_write_samples'])==3
    assert result['restart_seconds']==max(result['restart_write_samples'])
    assert result['weights_seconds']==max(result['weights_write_samples'])
    assert len(list((tmp_path/'probes/io/restart').glob('*.pt')))==2
