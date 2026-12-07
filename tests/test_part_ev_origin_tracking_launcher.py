from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import pytest
from part_ev_origin_tracking import submission as S,protocol as P
from part_ev_origin_tracking.config import TASK,POLICY,PLATFORM,SCHEMA,science_hash
from scripts import submit_part_ev_origin_tracking as CLI,run_part_ev_origin_tracking as DRIVER


@pytest.fixture
def launch(tmp_path):
    return dict(content_hash='a'*64,account='reu-aisocial',python='/existing/python',auto_production=True,
        output=str(tmp_path),resources=PLATFORM)


def plan():
    return P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=dict(train_hours=200,evaluate_hours=3)))


def test_requests_have_one_gpu_no_extra_controls_and_cpu_summary(tmp_path,launch):
    for phase in ('prepare','benchmark','summary','dispatch','train','evaluate','report'):
        args=S.request(tmp_path,launch,phase,plan=plan())
        assert '--no-requeue' in args and not any('array' in v for v in args)
        assert args[-1]==phase and str(tmp_path) in args
        if phase in ('benchmark','train','evaluate'):
            assert '--gres=gpu:gh200:1' in args and '--cpus-per-task=12' in args and '--mem=128G' in args
            assert '--signal=B:TERM@900' in args
        else:assert not any('gres=' in v or 'signal=' in v for v in args)
    with pytest.raises(ValueError):S.request(tmp_path,launch,'train')
    with pytest.raises(ValueError):S.request(tmp_path,launch,'benchmark',dependency='afterok:1;bad')


def test_sanitized_submission_but_frozen_imports(monkeypatch):
    for k in ('SBATCH_GRES','NCCL_DEBUG','TORCH_NCCL_X','RANK','CUDA_VISIBLE_DEVICES','PYTHONPATH','EVORIGIN_STOP_FILE'):
        monkeypatch.setenv(k,'stale')
    env=S.environment('/env/bin/python','/output/source')
    assert env['PYTHONPATH']=='/output/source' and env['OMP_NUM_THREADS']=='4'
    assert not any(k in env for k in ('SBATCH_GRES','NCCL_DEBUG','TORCH_NCCL_X','RANK','CUDA_VISIBLE_DEVICES','EVORIGIN_STOP_FILE'))


@pytest.mark.parametrize('answer',['123 garbage','Submitted batch job 123','0','123\n124',''])
def test_ambiguous_sbatch_never_retries(monkeypatch,tmp_path,launch,answer):
    calls=[]
    def fake(argv,**kw):
        calls.append(argv)
        assert P.read(tmp_path/'pipeline_submissions.json')[0]['status']=='unknown'
        return answer
    monkeypatch.setattr(S,'command',fake)
    with pytest.raises(ValueError,match='Ambiguous'):S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')
    with pytest.raises(ValueError,match='Unknown'):S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')
    assert len(calls)==1


def test_valid_sbatch_ids_and_dependency_order(monkeypatch,tmp_path,launch):
    calls=[]
    def fake(argv,**kw):calls.append(argv);return str(100+len(calls))+';tigris'
    monkeypatch.setattr(S,'command',fake)
    first=S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')
    assert first=='101'
    S.submit_one(tmp_path,launch,'benchmark',prefix='pipeline',dependency='afterok:'+first)
    assert '--dependency=afterok:101' in calls[1]
    assert len(S.journal(tmp_path,'pipeline'))==2
    with pytest.raises(ValueError,match='already'):S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')


@pytest.mark.parametrize('limit,state',[('1-00:00:00','UP'),('20-00:00:00','DOWN'),('nonsense','UP')])
def test_live_partition_fail_closed(monkeypatch,tmp_path,launch,limit,state):
    monkeypatch.setattr(S,'command',lambda *a,**kw:f'PartitionName=tigris MaxTime={limit} State={state}')
    with pytest.raises(ValueError):S.check_partition(launch,[S.request(tmp_path,launch,'train',plan=plan())])


def test_live_partition_allows_measured_request(monkeypatch,tmp_path,launch):
    monkeypatch.setattr(S,'command',lambda *a,**kw:'PartitionName=tigris MaxTime=20-00:00:00 State=UP')
    S.check_partition(launch,[S.request(tmp_path,launch,'train',plan=plan())])


def configure_dispatch(monkeypatch,tmp_path,launch):
    p=plan();calls=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:p)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    def fake(argv,**kw):calls.append(argv);return str(200+len(calls))
    monkeypatch.setattr(S,'command',fake)
    return p,calls


def test_candidate_dispatch_idempotent_and_ordered(monkeypatch,tmp_path,launch):
    p,calls=configure_dispatch(monkeypatch,tmp_path,launch)
    first=S.dispatch(tmp_path)
    assert set(first['jobs'])=={'train','evaluate','report'} and len(calls)==3
    assert '--dependency=afterok:201' in calls[1] and '--dependency=afterok:202' in calls[2]
    assert S.dispatch(tmp_path)['status']=='already_submitted' and len(calls)==3
    assert P.checked(tmp_path/'production/campaign.json')==p


def test_initial_pipeline_includes_dispatch_without_provenance_waiver(monkeypatch,tmp_path):
    """Mock scheduler/environment, but use the real declared-contract check."""
    from part_ev_origin_tracking import audit
    repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(CLI,'ROOT',repo)
    output=repo/'checkpoints/part_ev_origin_tracking/new';calls=[]
    intended=dict(content_hash='a'*64,auto_production=True,environment={'unit_fixture':True},
        data='no_dataset_opened',measurement_contract_sha256=audit.CONTRACT_SHA256,
        python='/unit/python',account='unit_account',
        output=str(output),resources=PLATFORM)
    monkeypatch.setattr(CLI,'proposal',lambda *a,**kw:intended)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'command',lambda *a,**kw:'unit_commit')
    monkeypatch.setattr(S,'dirty_relevant',lambda *a:[])
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    monkeypatch.setattr(S,'freeze',lambda *a:intended)
    def submit(output,launch,phase,**kwargs):
        calls.append((phase,kwargs.get('dependency')));return str(300+len(calls))
    monkeypatch.setattr(S,'submit_one',submit)
    CLI.launch(CLI.parse(['--mode','pipeline','--platform','tigris','--output',str(output),'--reviewed']))
    assert calls==[('prepare',None),('benchmark','afterok:301'),('summary','afterany:302'),('dispatch','afterok:303')]
    assert not output.exists()  # No real frozen data or Slurm calls in this unit fixture.


def test_partial_dispatch_only_queues_missing_tail_after_accounting(monkeypatch,tmp_path,launch):
    p,calls=configure_dispatch(monkeypatch,tmp_path,launch)
    P.write(tmp_path/'production.json',p)
    S.submit_one(tmp_path,launch,'train',prefix='production',plan=p)
    with pytest.raises(ValueError,match='Partial'):S.dispatch(tmp_path)
    monkeypatch.setattr(S,'job_states',lambda ids:{i:'RUNNING' for i in ids})
    assert S.dispatch(tmp_path,reviewed=True)['status']=='submitted'
    assert [r[-1] for r in calls]==['train','evaluate','report']


def test_dispatch_never_writes_production_for_failed_evidence(monkeypatch,tmp_path,launch):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:(_ for _ in ()).throw(ValueError('not admitted')))
    with pytest.raises(ValueError,match='not admitted'):S.dispatch(tmp_path)
    assert not list(tmp_path.glob('production*'))


def test_reviewed_authority_required():
    for mode in ('pipeline','dispatch','resume','reconcile'):
        with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--output','x'])
    assert CLI.parse(['--mode','benchmark','--output','x']).reviewed is False


def test_cpu_summary_failure_is_not_success(monkeypatch,tmp_path,launch):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'review',lambda *a:dict(passed=False,complete=False,authorizes_training=False,failures=['missing']))
    assert DRIVER.main(SimpleNamespace(phase='summary',output=tmp_path))==1
    assert P.checked(tmp_path/'summary.json')['passed'] is False


def test_review_shows_frozen_failure_details_and_preserves_nonzero_exit(monkeypatch,tmp_path,launch,capsys):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    def fail(argv,**kw):
        raise subprocess.CalledProcessError(1,argv,output='{"passed": false, "failures": ["Missing restart"]}\n')
    monkeypatch.setattr(S,'command',fail)
    with pytest.raises(SystemExit) as exc:
        CLI.launch(CLI.parse(['--mode','review','--output',str(tmp_path)]))
    assert exc.value.code==1 and 'Missing restart' in capsys.readouterr().out


def test_plan_is_read_only_and_does_not_need_torch(tmp_path):
    root=Path(__file__).resolve().parents[1];output=root/'checkpoints/part_ev_origin_tracking/readonly_test_not_created'
    result=subprocess.run([os.sys.executable,'-B',str(root/'scripts/submit_part_ev_origin_tracking.py'),
        '--mode','plan','--output',str(output)],text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    assert 'Read-only' in result.stdout and not output.exists()
    code='import sys; from part_ev_origin_tracking import protocol,submission,evidence; assert "torch" not in sys.modules'
    result=subprocess.run([os.sys.executable,'-B','-c',code],cwd=root,text=True,capture_output=True)
    assert result.returncode==0,result.stderr


def test_resume_refuses_running_old_jobs_and_concurrent_lock(monkeypatch,tmp_path,launch):
    p,calls=configure_dispatch(monkeypatch,tmp_path,launch)
    monkeypatch.setattr(P,'load_production',lambda *a,**kw:p)
    S.submit_one(tmp_path,launch,'train',prefix='production',plan=p)
    monkeypatch.setattr(S,'job_states',lambda ids:{i:'RUNNING' for i in ids})
    with pytest.raises(ValueError,match='terminal'):S.resume(tmp_path)
    with P.file_lock(tmp_path/'.dispatch.lock',blocking=False):
        with pytest.raises(OSError):S.resume(tmp_path)
    assert len(calls)==1


def test_unknown_intent_reconciliation_checks_user_paths_and_command(monkeypatch,tmp_path,launch):
    monkeypatch.setattr(S,'command',lambda *a,**kw:'unknown')
    with pytest.raises(ValueError):S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(os,'getuid',lambda:123,raising=False)
    argv=P.read(tmp_path/'pipeline_submissions.json')[0]['request']
    import shlex
    name='evorigin_tigris_prepare'
    stdout=str(tmp_path/f'logs/{name}_456.out');stderr=str(tmp_path/f'logs/{name}_456.err')
    text=(f'JobId=456 JobName={name} UserId=ryreu(123) Account=reu-aisocial '
          f'StdOut={stdout} StdErr={stderr} SubmitLine='+shlex.join(argv))
    monkeypatch.setattr(S,'command',lambda *a,**kw:text.replace('UserId=ryreu(123)','UserId=other(124)'))
    with pytest.raises(ValueError,match='uniquely match'):S.reconcile(tmp_path,'pipeline','prepare','456')
    monkeypatch.setattr(S,'command',lambda *a,**kw:text)
    assert S.reconcile(tmp_path,'pipeline','prepare','456')['job']=='456'
    assert S.journal(tmp_path,'pipeline')[0]['status']=='recorded'


def test_frozen_source_inventory_and_dirty_source_rejection(tmp_path):
    repo=tmp_path/'repo';repo.mkdir()
    def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.STDOUT)
    git('init','-q');git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    required=set(P.SOURCE_FILES)|{'part_ev_origin_tracking/model.py','part_ev_origin_tracking/protocol.py',
        'part_ev_origin_tracking/fitting.py','part_ev_origin_tracking/geometry.py','part_ev_origin_tracking/audit.py',
        'part_ev_origin_tracking/quality.py',
        'part_ev_origin_tracking/head.py','part_ev_origin_tracking/oracle.py'}
    for name in required:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n')
    git('add','.');git('commit','-qm','fixture')
    output=repo/'checkpoints/part_ev_origin_tracking/run'
    frozen=S.freeze(repo,output,dict(schema=SCHEMA,output=str(output)))
    assert P.verify_snapshot(output)==frozen['source_sha256']
    (repo/'part_ev_origin_tracking/fitting.py').write_text('# live change\n')
    assert P.verify_snapshot(output)==frozen['source_sha256']
    with pytest.raises(ValueError,match='Commit/push/pull'):S.freeze(repo,output.parent/'next',{})
    (output/'source/part_ev_origin_tracking/fitting.py').write_text('# frozen tampering\n')
    with pytest.raises(ValueError,match='Frozen source'):P.verify_snapshot(output)


def test_complete_frozen_dependency_closure_imports_and_builds_without_live_checkout(tmp_path):
    import shutil
    live=Path(__file__).resolve().parents[1];repo=tmp_path/'complete_repo';repo.mkdir()
    paths=set(P.SOURCE_FILES)
    for package in P.SOURCE_PACKAGES:
        paths.update(p.relative_to(live).as_posix() for p in (live/package).rglob('*')
                     if p.is_file() and P.source_allowed(p.relative_to(live).as_posix()))
    for relative in paths:
        path=repo/relative;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(live/relative,path)
    def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.STDOUT)
    git('init','-q');git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    git('add','.');git('commit','-qm','complete snapshot fixture')
    output=repo/'checkpoints/part_ev_origin_tracking/run'
    proposal=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),repo=str(repo),platform='tigris',
        measurement_contract_sha256=P.CONTRACT_SHA256,
        resources=PLATFORM,policy=POLICY,tasks=[TASK],auto_production=False,max_train_hours=480,
        max_evaluate_hours=24,storage_policy='owned_remaining_plus_reserve_v1',python=os.sys.executable)
    S.freeze(repo,output,proposal)
    code=('from pathlib import Path; from part_ev_origin_tracking import protocol as P; '
          'from part_ev_origin_tracking.model import build_model; P.verify_host=lambda r:None; '
          'P.load_launch(Path.cwd().parent,worker=True); '
          'assert sum(p.numel() for p in build_model().parameters())==2365872; '
          'from part_ev_origin_tracking.public_audit import run; '
          'r=run();assert r["public_source_checks_passed"] and not r["geometry_admitted"]; '
          'from part_ev_origin_tracking.audit import require_contract; '
          'assert require_contract()["submission_contract_ready"]; '
          'from part_ev_origin_tracking.quality import expected_preprocessing; '
          'assert expected_preprocessing()["inputs"]["pf_features"][11]=="part_d0"; '
          'P.load_launch(Path.cwd().parent,worker=True)')
    env=dict(os.environ,PYTHONPATH=str(output/'source'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2')
    result=subprocess.run([os.sys.executable,'-B','-c',code],cwd=output/'source',env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    P.verify_snapshot(output)

