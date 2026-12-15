from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import pytest
from part_ev_latent_forest_sporc import submission as S,protocol as P
from part_ev_latent_forest_sporc.config import TASK,POLICY,PLATFORM,SCHEMA,science_hash
from scripts import submit_part_ev_latent_forest_sporc as CLI,run_part_ev_latent_forest_sporc as DRIVER


@pytest.fixture
def launch(tmp_path):
    return dict(content_hash='a'*64,account='reu-aisocial',python='/existing/python',auto_production=True,
        output=str(tmp_path),resources=PLATFORM,single_training_allocation=True)


def plan():
    return P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=dict(train_hours=200,evaluate_hours=3,segments=1,train_allocations_minutes=[12000],continuation_attempt_boundaries=[0,1000000])))


def test_requests_have_two_training_gpus_no_extra_controls_and_cpu_summary(tmp_path,launch):
    for phase in ('prepare','benchmark','summary','dispatch','train','evaluate','report'):
        args=S.request(tmp_path,launch,phase,plan=plan())
        assert '--no-requeue' in args and not any('array' in v for v in args)
        assert args[-1]==phase and str(tmp_path) in args
        if phase in ('benchmark','train','evaluate'):
            assert ('--gres=gpu:a100:1' if phase=='evaluate' else '--gres=gpu:a100:2') in args and '--cpus-per-task=8' in args and '--mem=128G' in args
            assert '--signal=B:TERM@900' in args
        else:assert not any('gres=' in v or 'signal=' in v for v in args)
    with pytest.raises(ValueError):S.request(tmp_path,launch,'train')
    with pytest.raises(ValueError):S.request(tmp_path,launch,'benchmark',dependency='afterok:1;bad')


def test_new_launch_defaults_to_full_single_allocation_independently_of_aggregate_cost(monkeypatch,tmp_path):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    output=tmp_path/'checkpoints/part_ev_latent_forest_sporc/five_day_candidate'
    args=CLI.parse(['--mode','pipeline','--reviewed','--output',str(output)])
    proposal=CLI.proposal(args,inspect_environment=False)
    assert args.allocation_hours is None and proposal['allocation_limit_hours'] is None
    assert proposal['single_training_allocation'] is True
    assert proposal['max_train_hours']==480 and proposal['auto_production'] is True
    args=CLI.parse(['--mode','plan','--output',str(output),'--max-train-hours','600'])
    proposal=CLI.proposal(args,inspect_environment=False)
    assert proposal['allocation_limit_hours'] is None and proposal['max_train_hours']==600
    assert proposal['single_training_allocation'] is True


def test_per_job_five_day_ceiling_is_enforced_without_truncating_work(tmp_path,launch):
    launch=dict(launch,allocation_limit_hours=120)
    for phase in ('train','evaluate'):
        p=plan();p['recommendation'].update(train_hours=120,evaluate_hours=120,train_allocations_minutes=[7200])
        assert '--time=7200' in S.request(tmp_path,launch,phase,plan=p)
        p['recommendation'].update(train_hours=121,evaluate_hours=121,train_allocations_minutes=[7260])
        with pytest.raises(ValueError,match='per-job walltime ceiling'):S.request(tmp_path,launch,phase,plan=p)
    p=plan();p['recommendation']['train_allocations_minutes']=[7201,7200]
    with pytest.raises(ValueError,match='per-job walltime ceiling'):S.request(tmp_path,dict(launch,single_training_allocation=False),'train_000',plan=p)
    # Existing explicitly frozen policies are not rewritten to the new default.
    assert '--time=12000' in S.request(tmp_path,dict(launch,allocation_limit_hours=240),'train',plan=plan())


@pytest.mark.parametrize('cuda,nccl',[(None,True),('12.1',False)])
def test_initial_environment_preflight_requires_cuda_and_nccl_without_a_gpu_probe(tmp_path,monkeypatch,cuda,nccl):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    monkeypatch.setattr(CLI.platform,'system',lambda:'Linux');monkeypatch.setattr(CLI.platform,'machine',lambda:'x86_64')
    monkeypatch.setattr(S,'command',lambda *a,**kw:json.dumps(dict(torch_cuda=cuda,distributed_capabilities=dict(available=True,nccl=nccl))))
    args=CLI.parse(['--mode','plan','--output',str(tmp_path/'checkpoints/part_ev_latent_forest_sporc/preflight')])
    with pytest.raises(ValueError,match='CUDA/NCCL'):CLI.proposal(args)


def test_sanitized_submission_but_frozen_imports(monkeypatch):
    for k in ('SBATCH_GRES','SLURM_JOB_ID','NCCL_DEBUG','TORCH_NCCL_X','RANK','CUDA_VISIBLE_DEVICES','PYTHONPATH','EVLATENTFOREST_STOP_FILE','EVLATENTFOREST_SPORC_STOP_FILE'):
        monkeypatch.setenv(k,'stale')
    env=S.environment('/env/bin/python','/output/source')
    assert env['PYTHONPATH']=='/output/source' and env['OMP_NUM_THREADS']=='2'
    assert not any(k in env for k in ('SBATCH_GRES','SLURM_JOB_ID','NCCL_DEBUG','TORCH_NCCL_X','RANK','CUDA_VISIBLE_DEVICES','EVLATENTFOREST_STOP_FILE','EVLATENTFOREST_SPORC_STOP_FILE'))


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
    def fake(argv,**kw):calls.append(argv);return str(100+len(calls))+';sporc'
    monkeypatch.setattr(S,'command',fake)
    first=S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')
    assert first=='101'
    S.submit_one(tmp_path,launch,'benchmark',prefix='pipeline',dependency='afterok:'+first)
    assert '--dependency=afterok:101' in calls[1]
    assert len(S.journal(tmp_path,'pipeline'))==2
    with pytest.raises(ValueError,match='already'):S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')


@pytest.mark.parametrize('limit,state',[('1-00:00:00','UP'),('20-00:00:00','DOWN'),('nonsense','UP')])
def test_live_partition_fail_closed(monkeypatch,tmp_path,launch,limit,state):
    monkeypatch.setattr(S,'command',lambda *a,**kw:f'PartitionName=sporc MaxTime={limit} State={state}')
    with pytest.raises(ValueError):S.check_partition(launch,[S.request(tmp_path,launch,'train',plan=plan())])


def test_live_partition_allows_measured_request(monkeypatch,tmp_path,launch):
    monkeypatch.setattr(S,'command',lambda *a,**kw:'PartitionName=sporc MaxTime=20-00:00:00 State=UP')
    S.check_partition(launch,[S.request(tmp_path,launch,'train',plan=plan())])


def configure_dispatch(monkeypatch,tmp_path,launch):
    p=plan();calls=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:p)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:{'fixture':'fake_Slurm_controller_only'})
    def fake(argv,**kw):calls.append(argv);return str(200+len(calls))
    monkeypatch.setattr(S,'command',fake)
    return p,calls


def test_candidate_dispatch_idempotent_and_ordered(monkeypatch,tmp_path,launch):
    p,calls=configure_dispatch(monkeypatch,tmp_path,launch)
    first=S.dispatch(tmp_path)
    assert set(first['jobs'])=={'train','complete','evaluate','report'} and len(calls)==4
    assert '--dependency=afterany:201' in calls[1] and '--dependency=afterok:202' in calls[2]
    assert S.dispatch(tmp_path)['status']=='already_submitted' and len(calls)==4
    assert P.checked(tmp_path/'production/campaign.json')==p


def test_partial_dispatch_only_queues_missing_tail_after_accounting(monkeypatch,tmp_path,launch):
    p,calls=configure_dispatch(monkeypatch,tmp_path,launch)
    P.write(tmp_path/'production.json',p)
    S.submit_one(tmp_path,launch,'train',prefix='production',plan=p)
    with pytest.raises(ValueError,match='Partial'):S.dispatch(tmp_path)
    monkeypatch.setattr(S,'job_states',lambda ids:{i:'RUNNING' for i in ids})
    assert S.dispatch(tmp_path,reviewed=True)['status']=='submitted'
    assert [r[-1] for r in calls]==['train','complete','evaluate','report']


def test_dispatch_never_writes_production_for_failed_evidence(monkeypatch,tmp_path,launch):
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:{'fixture':'fake_Slurm_controller_only'})
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:(_ for _ in ()).throw(ValueError('not admitted')))
    with pytest.raises(ValueError,match='not admitted'):S.dispatch(tmp_path)
    assert not list(tmp_path.glob('production*'))


def test_reviewed_authority_required():
    for mode in ('pipeline','dispatch','resume','reconcile','repair'):
        with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--output','x'])
    assert CLI.parse(['--mode','benchmark','--output','x']).reviewed is False


def test_initial_pipeline_and_reviewed_missing_tail_repair(monkeypatch,tmp_path,launch):
    calls=[]
    def fake(argv,**kw):calls.append(argv);return str(500+len(calls))
    monkeypatch.setattr(S,'command',fake);monkeypatch.setattr(S,'preflight',lambda *a:None)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    S.submit_one(tmp_path,launch,'prepare',prefix='pipeline')
    with pytest.raises(ValueError,match='reviewed repair'):S.finish_pipeline(tmp_path,launch)
    monkeypatch.setattr(S,'job_states',lambda ids:{i:'RUNNING' for i in ids})
    result=S.finish_pipeline(tmp_path,launch,reviewed=True)
    assert set(result['jobs'])=={'prepare','benchmark','summary','dispatch'}
    assert [c[-1] for c in calls]==['prepare','benchmark','summary','dispatch']
    assert '--dependency=afterany:502' in calls[2] and '--dependency=afterok:503' in calls[3]
    assert S.finish_pipeline(tmp_path,launch)['status']=='already_queued' and len(calls)==4


def test_cpu_summary_failure_is_not_success(monkeypatch,tmp_path,launch):
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'review',lambda *a:dict(passed=False,complete=False,authorizes_training=False,failures=['missing']))
    assert DRIVER.main(SimpleNamespace(phase='summary',output=tmp_path))==1
    assert P.checked(tmp_path/'summary.json')['passed'] is False


def test_plan_is_read_only_and_does_not_need_torch(tmp_path):
    root=Path(__file__).resolve().parents[1];output=root/'checkpoints/part_ev_latent_forest_sporc/readonly_test_not_created'
    result=subprocess.run([os.sys.executable,'-B',str(root/'scripts/submit_part_ev_latent_forest_sporc.py'),
        '--mode','plan','--output',str(output)],text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    assert 'Read-only' in result.stdout and not output.exists()
    assert '"requested_allocation_limit_hours": null' in result.stdout
    assert '"single_training_allocation": true' in result.stdout
    assert '"aggregate_train_cost_limit_hours": 480' in result.stdout
    code='import sys; from part_ev_latent_forest_sporc import protocol,submission,evidence; assert "torch" not in sys.modules'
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
    name='evlatentforest_sporc_prepare'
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
    required=set(P.SOURCE_FILES)|S.REQUIRED_FILES
    for name in required:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n')
    git('add','.');git('commit','-qm','fixture')
    output=repo/'checkpoints/part_ev_latent_forest_sporc/run'
    frozen=S.freeze(repo,output,dict(schema=SCHEMA,output=str(output)))
    assert P.verify_snapshot(output)==frozen['source_sha256']
    (repo/'part_ev_latent_forest_sporc/config.py').write_text('# live change\n')
    assert P.verify_snapshot(output)==frozen['source_sha256']
    with pytest.raises(ValueError,match='Commit/push/pull'):S.freeze(repo,output.parent/'next',{})
    (output/'source/part_ev_latent_forest_sporc/config.py').write_text('# frozen tampering\n')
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
    output=repo/'checkpoints/part_ev_latent_forest_sporc/run'
    proposal=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),repo=str(repo),platform='sporc',
        resources=PLATFORM,policy=POLICY,tasks=[TASK],auto_production=False,max_train_hours=480,
        max_evaluate_hours=24,single_training_allocation=True,allocation_limit_hours=480,storage_policy='owned_remaining_plus_reserve_v1',python=os.sys.executable)
    S.freeze(repo,output,proposal)
    code=('import importlib; from pathlib import Path; from part_ev_latent_forest_sporc import protocol as P; '
          'from part_ev_latent_forest_sporc.submission import REQUIRED_FILES; '
          '[importlib.import_module(n[:-3].replace("/",".")) for n in REQUIRED_FILES]; '
          'from part_ev_latent_forest_sporc.model import build_model; P.verify_host=lambda r:None; '
          'P.load_launch(Path.cwd().parent,worker=True); '
          'P.runtime_environment(); assert sum(p.numel() for p in build_model().parameters())==2383690; '
          'P.load_launch(Path.cwd().parent,worker=True); '
          'assert P.review(Path.cwd().parent)["passed"] is False; '
          'from part_ev_latent_forest_sporc.status import display; display(Path.cwd().parent)')
    env=dict(os.environ,PYTHONPATH=str(output/'source'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2')
    result=subprocess.run([os.sys.executable,'-B','-c',code],cwd=output/'source',env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    P.verify_snapshot(output)
