import json
from types import SimpleNamespace
import pytest
from scripts import run_part_ev_decay_candidate as W
from part_ev_decay_candidate import backend as B,protocol as P,submission as S,reporting


@pytest.fixture
def worker(tmp_path,monkeypatch):
    output=tmp_path/'output';output.mkdir();benchmark=tmp_path/'donor'
    pending={'prepared':'authenticated'}
    launch=dict(output=str(output),benchmark=str(benchmark),python=W.sys.executable,
        platform='tigris',resources=P.RESOURCES,summary_job='1351044',pending=pending)
    spec=P.hashed(dict(production_arms=['decay'],authorizes_control_training=False))
    calls=[]
    class Engine:
        def verify_runtime(self,*a):calls.append('runtime')
        def train(self,*a):calls.append(('train',a))
        def evaluate(self,*a):calls.append(('evaluate',a))
    engine=Engine()
    def setup(launch,*,training=True):
        assert launch['platform']=='tigris' and launch['resources']['gpus']==1
        calls.append(('setup',training));return 0,1,'cpu',{'name':'admitted GH200'}
    backend=SimpleNamespace(R=SimpleNamespace(setup=setup),E=object(),C=SimpleNamespace(POLICY={'shutdown_margin':900}))
    monkeypatch.setattr(W,'CONTROLLER',output/'source')
    monkeypatch.setattr(W,'platform',SimpleNamespace(system=lambda:'Linux',machine=lambda:'aarch64'))
    monkeypatch.setattr(P,'load_launch',lambda path:launch);monkeypatch.setattr(P,'storage',lambda *a:0)
    monkeypatch.setattr(B,'bootstrap',lambda *a:backend)
    def inspect_pending(*a):calls.append('prepared_evidence');return pending,{}
    def inspect(*a):calls.append('raw_evidence');return {'candidate_recommendation':{'train_hours':200,'evaluate_hours':3}},{}
    monkeypatch.setattr(B,'inspect_pending',inspect_pending);monkeypatch.setattr(B,'inspect_benchmark',inspect)
    monkeypatch.setattr(B,'production_spec',lambda *a:spec)
    monkeypatch.setattr(B,'artifact_protocol',lambda *a:object());monkeypatch.setattr(B,'bind_engine',lambda *a:engine)
    P.write(output/'production.json',spec)
    monkeypatch.setattr(S,'owner_path',lambda *a:output/'owner.json');P.write(output/'owner.json',S.owner(launch,spec))
    monkeypatch.delenv('SLURM_JOB_END_TIME',raising=False)
    return output,launch,spec,backend,engine,calls


@pytest.mark.parametrize('phase',['train','evaluate'])
def test_worker_reauthenticates_before_original_single_gh200_runtime(worker,phase):
    out,_,_,_,_,calls=worker
    assert W.main(W.parse(['--phase',phase,'--output',str(out)]))==0
    assert calls[:2]==['prepared_evidence','raw_evidence'] and ('setup',phase=='train') in calls
    assert calls[-1][0]==phase and calls[-1][1][2]=='decay'


def test_attachment_worker_needs_only_prepared_evidence_not_future_gpu_results(worker,monkeypatch):
    out,_,_,_,_,calls=worker
    monkeypatch.setattr(S,'attach',lambda *a:dict(status='attached'))
    assert W.main(W.parse(['--phase','attach','--output',str(out)]))==0
    assert calls==['prepared_evidence']


def test_raw_failure_blocks_dispatch_even_if_dependency_was_completed(worker,monkeypatch):
    out,_,_,_,_,calls=worker
    def fail(*a):raise ValueError('benchmark raw evidence did not pass')
    monkeypatch.setattr(B,'inspect_benchmark',fail)
    monkeypatch.setattr(S,'dispatch',lambda *a:calls.append('SHOULD NOT SUBMIT'))
    with pytest.raises(ValueError,match='did not pass'):W.main(W.parse(['--phase','dispatch','--output',str(out)]))
    assert calls==['prepared_evidence']


def test_changed_owner_stops_before_gpu_setup(worker):
    out,_,_,_,_,calls=worker;P.write(out/'owner.json',{'foreign':True})
    with pytest.raises(ValueError,match='owner changed'):W.main(W.parse(['--phase','train','--output',str(out)]))
    assert calls==['prepared_evidence','raw_evidence']


def test_report_audits_only_decay_and_has_no_paired_or_test_claim(tmp_path,monkeypatch):
    result=dict(metrics=dict(accuracy=.86,macro_auc_ovo=.987,qcd_rejection={'Hbb':{'0.5':dict(rejection=None)}}),
        best_check=49,validation_checks=[dict(check=49,step=980000,accuracy=.86)])
    calls=[]
    def audit(output,spec,arm):calls.append(arm);return result
    engine=SimpleNamespace(audit_training=audit)
    def validate(root,spec,task,trained,*,recompute):
        assert task==P.TASK and trained==result and recompute=='admitted metrics';return result,None
    monkeypatch.setattr('part_ev_message_study.controls.validate_evaluation',validate)
    spec=dict(content_hash='prod',benchmark='donor',benchmark_sha256='bench',source_sha256='frozen',
        controller_source_sha256='controller',resources=P.RESOURCES,models=[{'arm':'decay'}])
    backend=SimpleNamespace(E=SimpleNamespace(classification_metrics='admitted metrics'))
    row=reporting.report(tmp_path,spec,engine,backend)
    assert calls==['decay'] and row['new_control_trained'] is False and row['independent_test'] is False
    assert P.checked(tmp_path/'production/reports/decay_candidate_report.json')==row


def test_control_and_replacement_dependency_not_available_in_worker_cli():
    with pytest.raises(SystemExit):W.parse(['--phase','train','--output','/new','--arm','control'])
    with pytest.raises(SystemExit):W.parse(['--phase','dispatch','--output','/new','--summary-job','12'])
