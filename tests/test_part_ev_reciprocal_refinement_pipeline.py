from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import pytest
from part_ev_reciprocal_refinement import protocol as P,submission as S
from part_ev_reciprocal_refinement.config import SCHEMA,PLATFORM,POLICY,TASK,SCIENCE,science_hash
from part_ev_reciprocal_refinement.continuation import recommend,production_order

ROOT=Path(__file__).resolve().parents[1]

def launch_row(root):
    return dict(content_hash='a'*64,output=str(root),repo=str(root.parent.parent),python=sys.executable,
      account='fixture',qos='normal',auto_production=True,allocation_limit_hours=120,
      max_train_hours=None,max_evaluate_hours=None,single_training_allocation=True,
      resources=PLATFORM,policy=POLICY)

def plan_row():
    return P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=dict(
      segments=1,train_allocations_minutes=[600],continuation_attempt_boundaries=[0,1000000],train_hours=10,evaluate_hours=1,evaluate_minutes=60)))

@pytest.fixture
def scheduler(monkeypatch,tmp_path):
    root=tmp_path/'output';launch=launch_row(root);calls=[]
    def command(argv,**kwargs):
        assert argv[0]=='sbatch'  # No real scheduler process is ever launched.
        calls.append(argv);return str(1000+len(calls))
    monkeypatch.setattr(S,'command',command)
    monkeypatch.setattr(S,'preflight',lambda *a,**kw:None)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:{})
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *_:plan_row())
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a,**kw:None)
    return root,launch,calls

def test_initial_prequeued_dispatch_and_exactly_one_production_chain(scheduler):
    root,launch,calls=scheduler
    first=S.finish_pipeline(root,launch)
    assert list(first['jobs'])==['prepare','benchmark','summary','dispatch']
    assert '--dependency=afterok:1001' in calls[1]
    assert '--dependency=afterany:1002' in calls[2]
    assert '--dependency=afterok:1003' in calls[3]
    assert S.finish_pipeline(root,launch)['status']=='already_queued'
    result=S.dispatch(root)
    assert list(result['jobs'])==['train','complete','evaluate','report']
    assert '--dependency=afterany:1005' in calls[5]
    assert len(calls)==8
    assert S.dispatch(root)['status']=='already_submitted'
    assert len(calls)==8
    assert len([r for r in S.journal(root,'production') if r['phase']=='train'])==1

def test_green_summary_cannot_override_failed_raw_reconstruction(scheduler,monkeypatch):
    root,launch,calls=scheduler;S.finish_pipeline(root,launch)
    P.write(root/'summary.json',P.hashed(dict(passed=True)))
    def reject(_):raise ValueError('Deliberately invalid raw gradients')
    monkeypatch.setattr(P,'production_spec',reject)
    with pytest.raises(ValueError,match='raw gradients'):S.dispatch(root)
    assert len(calls)==4

def test_unknown_ack_and_partial_tail_never_duplicate_training(scheduler,monkeypatch):
    root,launch,calls=scheduler;S.finish_pipeline(root,launch)
    def partial(argv,**kwargs):
        calls.append(argv)
        return '2001' if argv[-1]=='train' else 'unknown_ack'
    monkeypatch.setattr(S,'command',partial)
    with pytest.raises(ValueError,match='acknowledgement'):S.dispatch(root)
    assert [r['status'] for r in P.read(root/'production_submissions.json')]==['recorded','unknown']
    with pytest.raises(ValueError,match='Unknown'):S.dispatch(root)
    assert len([a for a in calls if a[-1]=='train'])==1

def test_timeout_intent_durable_and_no_blind_retry(scheduler,monkeypatch):
    root,launch,calls=scheduler
    def timeout(argv,**kwargs):calls.append(argv);raise subprocess.TimeoutExpired(argv,1)
    monkeypatch.setattr(S,'command',timeout)
    with pytest.raises(subprocess.TimeoutExpired):S.submit_one(root,launch,'prepare',prefix='pipeline')
    assert P.read(root/'pipeline_submissions.json')[0]['status']=='unknown'
    with pytest.raises(ValueError):S.submit_one(root,launch,'prepare',prefix='pipeline')
    assert len(calls)==1

def test_kernel_dispatch_lock(scheduler):
    root,launch,calls=scheduler
    with P.file_lock(root/'.dispatch.lock',blocking=False):
        with pytest.raises((OSError,BlockingIOError)):S.dispatch(root)
    assert not calls

def test_requests_resources_and_measured_chain():
    launch=launch_row(Path('fixture'));plan=plan_row()
    assert '--time=135' in S.request('fixture',launch,'benchmark')
    assert POLICY['max_seconds']==7200 and POLICY['max_seconds']+POLICY['shutdown_margin']==135*60
    for phase,cpu,mem in [('prepare',4,16),('summary',4,16),('dispatch',2,8),('complete',2,8),('report',4,32)]:
        request=S.request('fixture',launch,phase,plan=plan)
        assert f'--cpus-per-task={cpu}' in request and f'--mem={mem}G' in request
        assert '--gres=gpu:gh200:1' not in request
    assert '--gres=gpu:gh200:1' in S.request('fixture',launch,'train',plan=plan)
    assert '--qos=normal' in S.request('fixture',launch,'benchmark')
    with pytest.raises(ValueError):S.request('fixture',launch,'train')
    timed=dict(training={'windows':[{'seconds':1000.,'steps':1000}]},stress={'seconds':40.,'measured_steps':40})
    validation={'seconds':100.,'metric_seconds':5.};io=dict(restart_seconds=1.,weights_seconds=.5,weights_load_seconds=.3)
    replay=dict(train_seconds_per_batch=.01,val_seconds_per_batch=.01)
    finite=dict(processing_seconds=50.,write_seconds=.1,read_seconds=.1)
    short=dict(launch,allocation_limit_hours=120,max_train_hours=960)
    with pytest.raises(ValueError,match='no clamping or automatic splitting'):recommend(timed,validation,io,10.,replay,30.,finite,short,audit_seconds=10.)
    result=recommend(timed,validation,io,10.,replay,30.,finite,dict(short,allocation_limit_hours=None),audit_seconds=10.)
    assert result['segments']==1
    assert result['continuation_attempt_boundaries'][0]==0 and result['continuation_attempt_boundaries'][-1]==1000000
    assert sum(result['train_allocations_minutes'])*60<=960*3600
    assert result['train_allocations_minutes'][0]>120*60
    assert production_order({'recommendation':result})[-3:]==['complete','evaluate','report']
    with pytest.raises(ValueError):recommend(timed,validation,io,10.,replay,30.,finite,dict(short,allocation_limit_hours=None,max_train_hours=1),audit_seconds=10.)

def test_owned_paths_and_frozen_contract_json(tmp_path):
    root=tmp_path/'owned'
    for path in ('../other','/absolute','a\\b','C:/other'):
        with pytest.raises(ValueError):P.owned(root,path)
    assert json.loads(json.dumps(SCIENCE))==SCIENCE
    assert isinstance(science_hash(),str) and len(science_hash())==64
    with pytest.raises(ValueError):P.data_records({'splits':{'test':{}}})

def test_actual_allocation_authentication_rejects_wrong_resources(scheduler,monkeypatch):
    root,launch,calls=scheduler;S.finish_pipeline(root,launch)
    owner='fixture_owner';monkeypatch.setattr(S,'scheduler_user',lambda:owner)
    row=S.journal(root,'pipeline')[1];job=row['job'];request=row['request']
    def accounting(cpu=12,qos='normal',state='RUNNING'):
        return '|'.join([job,'evreciprocalrefinement_tigris_benchmark',owner,'fixture','tigris',state,
          f'cpu={cpu},node=1,mem=128G,gres/gpu=1,gres/gpu:gh200=1','0:0',shlex.join(request),
          str(root/'logs/%x_%j.out'),str(root/'logs/%x_%j.err'),qos])
    monkeypatch.setattr(S,'command',lambda *a,**kw:accounting())
    assert S.allocation_identity({job:'benchmark'},launch,required_state='RUNNING')[job]['phase']=='benchmark'
    for kwargs in ({'cpu':4},{'qos':'foreign'},{'state':'FAILED'}):
        monkeypatch.setattr(S,'command',lambda *a,kwargs=kwargs,**kw:accounting(**kwargs))
        with pytest.raises(ValueError):S.allocation_identity({job:'benchmark'},launch,required_state='RUNNING')

@pytest.mark.parametrize('budget',[None,960])
def test_plan_cli_read_only_without_gpu_or_scheduler(tmp_path,budget):
    target=ROOT/'checkpoints/part_ev_reciprocal_refinement/pytest_read_only_plan_must_not_exist'
    assert not target.exists()
    argv=[sys.executable,'-B',str(ROOT/'scripts/submit_part_ev_reciprocal_refinement.py'),
      '--mode','plan','--platform','tigris','--output',str(target)]
    if budget is not None:argv+=['--max-train-hours',str(budget)]
    result=subprocess.run(argv,
      cwd=ROOT,text=True,capture_output=True,check=True)
    assert '"full_trainings": 1' in result.stdout and 'Read-only' in result.stdout
    assert '"requested_allocation_limit_hours": null' in result.stdout
    assert f'"aggregate_train_cost_limit_hours": {"null" if budget is None else budget}' in result.stdout
    assert not target.exists()

@pytest.mark.parametrize('seconds_per_attempt',[1.,2.,4.])
def test_benchmark_recommends_long_single_production_request_without_optional_cap(monkeypatch,seconds_per_attempt):
    # Hypothetical scheduler limits only; no assertion about current Tigris limits.
    launch=dict(launch_row(Path('fixture')),allocation_limit_hours=None)
    monkeypatch.setattr(S,'command',lambda *a,**kw:'State=UP MaxTime=60-00:00:00')
    launch['allocation_limit_hours']=S.allocation_limit(launch)
    assert launch['allocation_limit_hours']==1440
    if seconds_per_attempt>2:launch['allocation_limit_hours']=None
    timing=dict(training={'windows':[{'seconds':1000*seconds_per_attempt,'steps':1000}]},
                stress={'seconds':40*seconds_per_attempt,'measured_steps':40})
    result=recommend(timing,{'seconds':100.,'metric_seconds':5.},
      dict(restart_seconds=1.,weights_seconds=.5,weights_load_seconds=.3),10.,
      dict(train_seconds_per_batch=.01,val_seconds_per_batch=.01),30.,
      dict(processing_seconds=50.,write_seconds=.1,read_seconds=.1),launch,audit_seconds=10.)
    assert result['segments']==1 and result['continuation_attempt_boundaries']==[0,1000000]
    minutes=result['train_allocations_minutes'][0]
    if seconds_per_attempt>2:
        # This case needs more than the former960-hour example. Unlimited live
        # walltime must not inherit that example as a production cap.
        launch['allocation_limit_hours']=None
        result=recommend(timing,{'seconds':100.,'metric_seconds':5.},dict(restart_seconds=1.,weights_seconds=.5,weights_load_seconds=.3),10.,dict(train_seconds_per_batch=.01,val_seconds_per_batch=.01),30.,dict(processing_seconds=50.,write_seconds=.1,read_seconds=.1),launch,audit_seconds=10.)
        minutes=result['train_allocations_minutes'][0];assert minutes>960*60
    assert minutes>10*24*60
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=result))
    assert '--time='+str(minutes) in S.request('fixture',launch,'train',plan=plan)

def test_aggregate_requested_budget_includes_owned_recovery(scheduler):
    root,launch,calls=scheduler
    plan=plan_row();request=S.request(root,launch,'train',plan=plan)
    assert S.check_requested_training_budget(root,dict(launch,max_train_hours=10),[request])==600
    S.submit_one(root,launch,'train',prefix='production',plan=plan)
    with pytest.raises(ValueError,match='aggregate'):
        S.check_requested_training_budget(root,dict(launch,max_train_hours=10),[request])
    assert S.check_requested_training_budget(root,dict(launch,max_train_hours=20),[request])==1200

def test_reviewed_origin_cannot_be_reused_and_segmentation_is_rejected(scheduler,monkeypatch):
    root,launch,calls=scheduler
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=dict(segments=2,
      train_allocations_minutes=[600,600],continuation_attempt_boundaries=[0,500000,1000000],
      train_hours=20,evaluate_hours=1)))
    with pytest.raises(ValueError):S.submit_one(root,launch,'train_001',prefix='resume_001',plan=plan)
    plan=plan_row()
    job=S.submit_one(root,launch,'train',prefix='resume_001',plan=plan)
    monkeypatch.setenv('SLURM_JOB_ID',job)
    run=P.run_directory(root);P.write(run/'restart_index.json',P.hashed({'fixture':True}))
    origin=P.hashed(dict(reviewed=True,production_sha256=plan['content_hash'],first_phase='train',
      restart_index_sha256=P.sha(run/'restart_index.json'),old_jobs=['99']))
    P.write(root/'resume_001_origin.json',origin)
    assert S.enter_segment(root,plan,'train')==1000000
    P.write(run/'restart_index.json',P.hashed({'fixture':'changed'}))
    with pytest.raises(ValueError,match='origin'):S.enter_segment(root,plan,'train')

def test_full_continuation_bookkeeping_rejects_missing_replay(scheduler):
    from part_ev_reciprocal_refinement.engine import audit_continuations
    root,launch,calls=scheduler;plan=plan_row();plan['launch_sha256']=launch['content_hash']
    job=S.submit_one(root,launch,'train',prefix='production',plan=plan)
    row=dict(job=job,committed_attempt=0,train_replay_target_batches=0,validation_replay_target_batches=0,
      replay_seconds=0.,train_batches_replayed=0,validation_batches_replayed=0,
      observed_uncommitted_attempts_lower_bound=0,exact_uncommitted_attempts=None,entry_restart_sha256=None)
    path=P.run_directory(root)/'continuations.json'
    def publish():P.write(path,P.hashed(dict(production_sha256=plan['content_hash'],sessions=[row])))
    publish();assert audit_continuations(root,plan)['sessions']==[row]
    row['replay_seconds']=None;row['train_batches_replayed']=row['validation_batches_replayed']=None
    publish()
    with pytest.raises(ValueError,match='aborted'):audit_continuations(root,plan)
    row.update(replay_seconds=0.,train_batches_replayed=0,validation_batches_replayed=0,committed_attempt=1,
      train_replay_target_batches=1)
    publish()
    with pytest.raises(ValueError):audit_continuations(root,plan)

def test_recovery_includes_increasing_replay_and_rejects_infeasibility():
    from part_ev_reciprocal_refinement.continuation import recovery_feasibility
    r=dict(train_allocations_minutes=[10000],seconds_per_attempt=.1,validation_128k_seconds=1.,
      restart_write_seconds=.1,weights_write_seconds=.1,replay_train_seconds_per_batch=.001,
      replay_val_seconds_per_batch=.001,cold_start_seconds=10.,admission_audit_seconds=5.,shutdown_margin_seconds=900)
    state=dict(step=500000,validated_checks=25,train_batches_consumed=500000,validation_batches_consumed=62500)
    result=recovery_feasibility({'recommendation':r},state)
    assert result['projected_replay_seconds']==562.5 and result['remaining_attempts']==500000
    r['replay_train_seconds_per_batch']=10
    with pytest.raises(ValueError,match='including replay'):recovery_feasibility({'recommendation':r},state)

@pytest.mark.parametrize('phase',['prepare','benchmark','summary','dispatch','train','complete','evaluate','report'])
def test_unknown_ack_at_every_boundary_stays_unknown_without_retry(scheduler,monkeypatch,phase):
    root,launch,calls=scheduler
    def uncertain(argv,**kwargs):calls.append(argv);return ''
    monkeypatch.setattr(S,'command',uncertain)
    prefix='pipeline' if phase in ('prepare','benchmark','summary','dispatch') else 'production'
    for _ in range(2):
        with pytest.raises(ValueError):S.submit_one(root,launch,phase,prefix=prefix,plan=plan_row() if prefix=='production' else None)
    assert len(calls)==1
    assert P.read(root/(prefix+'_submissions.json'))[0]['status']=='unknown'

def test_shutdown_warning_uses_measured_commit_reserve():
    launch=launch_row(Path('fixture'));plan=plan_row();plan['recommendation']['shutdown_margin_seconds']=1800
    assert '--signal=B:TERM@1800' in S.request('fixture',launch,'train',plan=plan)

def test_measured_reserve_covers_both_selected_and_restart_writes():
    launch=dict(launch_row(Path('fixture')),allocation_limit_hours=None)
    timing=dict(training={'windows':[{'seconds':100.,'steps':1000}]},stress={'seconds':4.,'measured_steps':40})
    row=recommend(timing,{'seconds':100.,'metric_seconds':5.},
      dict(restart_seconds=800.,weights_seconds=600.,weights_load_seconds=10.),10.,
      dict(train_seconds_per_batch=.01,val_seconds_per_batch=.01),30.,
      dict(processing_seconds=50.,write_seconds=.1,read_seconds=.1),launch,audit_seconds=10.)
    assert row['shutdown_margin_seconds']==1400
    assert row['requested_train_seconds']>=row['train_seconds']+1400
    request=S.request('fixture',launch,'train',plan={'authorizes_training':True,'tasks':[TASK],'recommendation':row})
    assert '--signal=B:TERM@1400' in request

def test_owned_stop_file_and_shell_syntax():
    wrapper=(ROOT/'sbatch/run_part_ev_reciprocal_refinement.sh').read_text()
    assert 'EVRECIPROCALREFINEMENT_STOP_FILE' in wrapper and 'EVMEASUREMENTAXIAL_STOP_FILE' not in wrapper
    import shutil
    bash=shutil.which('bash')
    if sys.platform=='win32':bash='C:/Program Files/Git/bin/bash.exe'
    for name in ('run','submit'):
        subprocess.run([bash,'-n',str(ROOT/f'sbatch/{name}_part_ev_reciprocal_refinement.sh')],check=True,capture_output=True)

def test_foreign_cluster_ack_is_unknown_not_adopted(scheduler,monkeypatch):
    root,launch,calls=scheduler;launch['qos_preflight']={'cluster':'expected'}
    monkeypatch.setattr(S,'command',lambda *a,**kw:'1001;foreign')
    with pytest.raises(ValueError,match='Foreign'):S.submit_one(root,launch,'prepare',prefix='pipeline')
    assert P.read(root/'pipeline_submissions.json')[0]['status']=='unknown'
