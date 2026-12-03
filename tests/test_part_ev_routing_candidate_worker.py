import json
from types import SimpleNamespace
import pytest
from scripts import run_part_ev_routing_candidate as W
from part_ev_routing_candidate import backend as B,protocol as P,submission as S,reporting


@pytest.fixture
def worker(tmp_path,monkeypatch):
    output=tmp_path/'output';output.mkdir();benchmark=tmp_path/'passed'
    launch=dict(output=str(output),benchmark=str(benchmark),python=W.sys.executable,
        platform='sporc',resources=P.RESOURCES)
    spec=P.hashed(dict(production_arms=['routing'],authorizes_control_training=False))
    calls=[]
    class Engine:
        def verify_runtime(self,*a):calls.append('runtime')
        def train(self,*a):calls.append(('train',a))
        def evaluate(self,*a):calls.append(('evaluate',a))
    engine=Engine()
    def setup(launch,*,training=True):
        assert launch['platform']=='sporc' and launch['resources']['gpus']==2
        calls.append(('setup',training));return 0,1,'cpu',{'name':'admitted GPU'}
    backend=SimpleNamespace(R=SimpleNamespace(setup=setup),E=object(),C=SimpleNamespace(POLICY={'shutdown_margin':900}))
    monkeypatch.setattr(W,'CONTROLLER',output/'source')
    monkeypatch.setattr(W,'platform',SimpleNamespace(system=lambda:'Linux',machine=lambda:'x86_64'))
    monkeypatch.setattr(P,'load_launch',lambda path:launch);monkeypatch.setattr(P,'storage',lambda *a:0)
    monkeypatch.setattr(B,'bootstrap',lambda *a:backend)
    def inspect(*a):calls.append('raw_evidence');return {'candidate_recommendation':{'train_hours':273,'evaluate_hours':4}},{}
    monkeypatch.setattr(B,'inspect_benchmark',inspect);monkeypatch.setattr(B,'production_spec',lambda *a:spec)
    monkeypatch.setattr(B,'artifact_protocol',lambda *a:object());monkeypatch.setattr(B,'bind_engine',lambda *a:engine)
    P.write(output/'production.json',spec)
    monkeypatch.setattr(S,'owner_path',lambda *a:output/'owner.json')
    P.write(output/'owner.json',S.owner(launch,spec))
    monkeypatch.delenv('SLURM_JOB_END_TIME',raising=False)
    return output,launch,spec,backend,engine,calls


@pytest.mark.parametrize('phase',['train','evaluate'])
def test_worker_runs_only_routing_with_original_platform_runtime(worker,phase):
    output,_,_,_,_,calls=worker
    assert W.main(W.parse(['--phase',phase,'--output',str(output)]))==0
    assert calls[0]=='raw_evidence' and ('setup',phase=='train') in calls
    assert calls[-1][0]==phase and calls[-1][1][2]=='routing'


def test_review_never_sets_up_cuda_or_submits_jobs(worker,capsys):
    output,_,_,_,_,calls=worker
    assert W.main(W.parse(['--phase','review','--output',str(output)]))==0
    row=json.loads(capsys.readouterr().out)
    assert row['passed'] and row['production_arms']==['routing'] and row['authorizes_control_training'] is False
    assert calls==['raw_evidence']


def test_changed_production_or_owner_blocks_worker_before_gpu_setup(worker):
    output,_,_,_,_,calls=worker;P.write(output/'owner.json',{'output':'foreign'})
    with pytest.raises(ValueError,match='owner changed'):W.main(W.parse(['--phase','train','--output',str(output)]))
    assert calls==['raw_evidence']


def test_inspect_can_only_inspect_not_dispatch_without_output():
    with pytest.raises(SystemExit):W.parse(['--phase','dispatch','--benchmark','/passed'])
    with pytest.raises(SystemExit):W.parse(['--phase','train','--arm','control','--output','/new'])


def test_candidate_report_audits_only_routing_and_makes_no_new_control_claim(tmp_path,monkeypatch):
    result=dict(metrics=dict(accuracy=.86,macro_auc_ovo=.987,qcd_rejection={'Hbb':{'0.5':dict(rejection=None)}}),
        best_check=49,validation_checks=[dict(check=49,step=980000,accuracy=.86)])
    calls=[]
    def audit(output,spec,arm):calls.append(arm);return result
    engine=SimpleNamespace(audit_training=audit)
    def validate(root,spec,task,trained,*,recompute):
        assert task==P.TASK and trained==result and recompute=='admitted metrics';return result,None
    monkeypatch.setattr('part_ev_message_study.controls.validate_evaluation',validate)
    spec=dict(content_hash='prod',benchmark='passed',benchmark_sha256='bench',source_sha256='original',
        controller_source_sha256='controller',resources=P.RESOURCES,models=[{'arm':'routing'}])
    backend=SimpleNamespace(E=SimpleNamespace(classification_metrics='admitted metrics'))
    row=reporting.report(tmp_path,spec,engine,backend)
    assert calls==['routing'] and row['new_control_trained'] is False and row['production_arms']==['routing']
    assert row['independent_test'] is False and 'No paired-control' in row['note']
    assert P.checked(tmp_path/'production/reports/routing_candidate_report.json')==row
    assert 'ZB' in (tmp_path/'production/reports/routing_candidate_report.md').read_text()


def test_status_reads_progress_not_checkpoints_and_does_not_invent_check_51(tmp_path):
    run=tmp_path/'production/runs'/P.TASK['run_id']/'seed_101'
    P.write(run/'validation/check_01.json',dict(check=1,step=20000,accuracy=.83))
    log=tmp_path/'logs/evdrc_train_123.out';log.parent.mkdir()
    log.write_text(json.dumps(dict(stage='training',task=P.TASK,step=27500))+'\n')
    before=P.inventory(tmp_path);row=reporting.status(tmp_path)
    assert row['percent_to_next_validation_boundary']==37.5 and row['next_check']==2
    assert row['last_logged_or_validated_update']==27500 and P.inventory(tmp_path)==before
    log.write_text(json.dumps(dict(stage='training',task=P.TASK,step=40000))+'\n')
    assert reporting.status(tmp_path)['validation_pending']
    for i in range(2,51):P.write(run/'validation'/f'check_{i:02d}.json',dict(check=i,step=i*20000,accuracy=.83))
    row=reporting.status(tmp_path)
    assert row['percent_to_next_validation_boundary'] is None and row['next_check'] is None
    assert not row['validation_pending'] and not row['training_complete_marker']
