"""Synthetic controller tests: no RC checks, Slurm submissions or JetClass data."""
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_axial_half_sporc_allocation import policy as K,source,admission
from part_ev_axial_half_sporc_allocation.controller import Session

ROOT=Path(__file__).resolve().parents[1]


def recommendation():
    # Explicit synthetic component rates; full aggregate identity mirrors the
    # user-reported estimate without claiming these rates were measured.
    return dict(train_hours=655,train_seconds=2354340.,requested_train_seconds=2355240,
        train_allocations_minutes=[39254],continuation_attempt_boundaries=[0,1000000],segments=1,
        seconds_per_attempt=1.7,margin=1.3,cold_start_seconds=300.,shutdown_margin_seconds=900,
        validation_seconds=71000.,admission_audit_seconds=550.,validation_128k_seconds=142.,
        restart_write_seconds=27.5,weights_write_seconds=.8,
        replay_train_seconds_per_batch=.02,replay_val_seconds_per_batch=.1,
        evaluate_hours=6,evaluate_minutes=360)


def state(step=700000,checks=35):
    return dict(step=step,validated_checks=checks,train_batches_consumed=step,validation_batches_consumed=checks*2500)


@pytest.fixture
def setup(tmp_path,monkeypatch):
    c=import_module(K.PACKAGE+'.context').context();P=c.protocol;S=c.port('submission');T=c.port('continuation')
    out=tmp_path/'candidate';out.mkdir();(out/'logs').mkdir()
    P.write(out/'benchmark.json',P.hashed({'synthetic':True}))
    launch=P.hashed(dict(output=str(out),python=sys.executable,account='fixture',qos='fixture',
        qos_preflight={'cluster':'sporc'},auto_production=False,single_training_allocation=True,
        allocation_limit_hours=480,max_train_hours=None,source_sha256='a'*64))
    plan=P.hashed(dict(authorizes_training=True,tasks=[c.C.TASK],recommendation=recommendation(),
        source_sha256='a'*64,benchmark_sha256=P.sha(out/'benchmark.json'),launch_sha256=launch['content_hash'],
        runtime={'gpu':{'cuda_rng_state_bytes':None}}))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(admission,'construct',lambda *a:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:{})
    monkeypatch.setattr(source,'verify',lambda *a:dict(content_hash='c'*64))
    counter=[900];requests=[];states={};preflights=[];environments=[]
    def command(argv,**kw):
        if argv[0]=='sbatch':
            environments.append(dict(kw.get('env',{})))
            counter[0]+=1;requests.append(list(map(str,argv)));states[str(counter[0])]='PENDING'
            return str(counter[0])
        if argv[:3]==['scontrol','show','reservation']:
            assert kw['env']['TZ']==K.TIMEZONE
            return f'ReservationName={K.RESERVATION} StartTime={K.MAINTENANCE_START} EndTime={K.MAINTENANCE_END} Flags=MAINT'
        raise AssertionError('Unexpected external command '+str(argv))
    monkeypatch.setattr(S,'command',command)
    monkeypatch.setattr(S,'preflight',lambda output,launch,rs:preflights.extend(deepcopy(rs)))
    monkeypatch.setattr(S,'job_states',lambda jobs:{j:states[j] for j in jobs})
    monkeypatch.setattr(S,'environment',lambda *a,**kw:{})
    session=Session(out,c)
    clock=[K.LATEST_START_EPOCH-3600];monkeypatch.setattr(K,'wall_time',lambda:clock[0])
    return SimpleNamespace(c=c,P=P,S=S,T=T,out=out,launch=launch,plan=plan,session=session,
        requests=requests,states=states,preflights=preflights,clock=clock,environments=environments)


def test_first_request_is_7d_but_scientific_plan_remains_full(setup):
    f=setup;s=f.session;before=deepcopy(f.plan)
    with s.installed():
        result=s.start()
        assert list(result['jobs'])==['train','complete','evaluate','report']
        assert '--time=10080' in f.requests[0] and '--gres=gpu:a100:2' in f.requests[0]
        assert '--deadline=2027-01-04T08:00:00' in f.requests[0]
        assert all(env['TZ']==K.TIMEZONE for env in f.environments)
        assert not any(x.startswith('--time-min') for row in f.requests for x in row)
        assert not any(x.startswith('--deadline') for row in f.requests[1:] for x in row)
        assert '--signal=B:TERM@900' in f.requests[0]
        assert Path(f.requests[0][-3]).as_posix().endswith('/manual_allocation/source/sbatch/run_part_ev_axial_half_sporc_allocation.sh')
        assert '--dependency=afterany:901' in f.requests[1]
        assert '--dependency=afterok:902' in f.requests[2]
        assert '--time=360' in f.requests[2]
        assert s.start()['status']=='already_submitted' and len(f.requests)==4
        assert f.P.checked(f.out/'production.json')==before==f.plan
        s.audit_requests(f.plan)


def test_remaining_projection_preserves_original_equation_and_pending_validation():
    from part_ev_transformer_sporc.continuation import recovery_feasibility
    for x in (state(0,0),state(),state(720000,35),state(1000000,49)):
        original=recovery_feasibility(dict(recommendation=recommendation()),x)
        new=K.remaining(recommendation(),x)
        assert new['required_minutes']==original['required_minutes']
        assert new['projected_replay_seconds']==original['projected_replay_seconds']
        assert new['requested_minutes']==min(new['required_minutes'],K.RESUME_MAX_MINUTES)
    with pytest.raises(ValueError):K.remaining(recommendation(),state(1,1))
    bad=state();bad['train_batches_consumed']-=1
    with pytest.raises(ValueError):K.remaining(recommendation(),bad)


def test_policy_mutation_and_missing_authority_cannot_shorten_requests(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():
        with pytest.raises(ValueError,match='authority'):s.request(f.out,f.launch,'train',plan=f.plan)
    monkeypatch.setitem(K.POLICY,'first_training_minutes',1)
    with pytest.raises(ValueError,match='policy changed'):s.enrollment(f.plan,create=True)


def test_fake_scheduler_unknown_ack_does_not_duplicate_training(setup,monkeypatch):
    f=setup;s=f.session;count=[]
    original=f.S.command
    monkeypatch.setattr(f.S,'command',lambda *a,**kw:count.append(a) or 'ambiguous acknowledgement' if a[0][0]=='sbatch' else original(*a,**kw))
    with s.installed():
        with pytest.raises(ValueError,match='Ambiguous sbatch'):s.start()
        with pytest.raises(ValueError,match='Unknown/ambiguous'):s.start()
    assert len(count)==1
    assert f.P.read(f.out/'production_submissions.json')[0]['status']=='unknown'


def test_partial_chain_repair_never_submits_another_train(setup,monkeypatch):
    f=setup;s=f.session;real=s._submit;calls=[]
    def submit(*a,**kw):
        calls.append(a[2])
        if a[2]=='complete':raise OSError('stop before creating next intent')
        return real(*a,**kw)
    s._submit=submit
    with s.installed():
        with pytest.raises(OSError):s.start()
    s._submit=real
    with s.installed():
        result=s.repair('production');assert list(result['jobs'])==list(('train','complete','evaluate','report'))
        assert len([r for r in f.requests if r[-1]=='train'])==1
        assert s.repair('production')['status']=='already_submitted'


def test_raw_admission_failure_blocks_every_submission(setup,monkeypatch):
    f=setup
    monkeypatch.setattr(admission,'construct',lambda *a:(_ for _ in ()).throw(ValueError('raw gate failed')))
    with f.session.installed():
        with pytest.raises(ValueError,match='raw gate'):f.session.start()
    assert not f.requests and not (f.out/'production.json').exists()


def test_resume_hook_uses_measured_remaining_and_binds_final_pointer(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():s.start()
    f.clock[0]=K.MAINTENANCE_END_EPOCH+1
    for job in f.states:f.states[job]='FAILED'
    run=f.P.run_directory(f.out);pointer=run/'restart_index.json'
    f.P.write(pointer,f.P.hashed(dict(latest={'state':state()})))
    requested=[]
    def resume(output,*,use_previous=False):
        projected=f.T.recovery_feasibility(f.plan,state())
        assert projected==K.remaining(recommendation(),state())
        f.P.write(f.out/'resume_001_origin.json',f.P.hashed(dict(reviewed=True,production_sha256=f.plan['content_hash'],
            first_phase='train',restart_index_sha256=f.P.sha(pointer),old_jobs=list(f.states))))
        job=f.S.submit_one(f.out,f.launch,'train',prefix='resume_001',plan=f.plan)
        requested.append(job);return dict(status='resume_submitted',jobs={'train':job})
    monkeypatch.setattr(f.S,'resume',resume)
    with s.installed():
        s.resume();auth=s.load_auth('resume_001',f.plan)
        assert auth['training_minutes']==K.remaining(recommendation(),state())['requested_minutes']
        assert '--time='+str(auth['training_minutes']) in f.requests[-1]
        assert not any(x.startswith('--deadline') for x in f.requests[-1])
        assert auth['entry_restart_index_sha256']==f.P.sha(pointer)
        assert f.plan['recommendation']['train_allocations_minutes']==[39254]


def test_reviewed_previous_generation_is_bound_after_original_fallback(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():s.start()
    f.clock[0]=K.MAINTENANCE_END_EPOCH+1
    pointer=f.P.run_directory(f.out)/'restart_index.json'
    f.P.write(pointer,f.P.hashed(dict(latest={'state':state()})))
    previous=state(680000,34)
    def resume(output,*,use_previous=False):
        assert use_previous
        f.T.recovery_feasibility(f.plan,previous)
        f.P.write(pointer,f.P.hashed(dict(latest={'state':previous},fallback=True)))
        f.P.write(f.out/'resume_001_origin.json',f.P.hashed(dict(reviewed=True,production_sha256=f.plan['content_hash'],
            first_phase='train',restart_index_sha256=f.P.sha(pointer))))
        f.S.submit_one(f.out,f.launch,'train',prefix='resume_001',plan=f.plan)
        return {'status':'submitted'}
    monkeypatch.setattr(f.S,'resume',resume)
    with s.installed():
        s.resume(use_previous=True);auth=s.load_auth('resume_001',f.plan)
        assert auth['entry_state']==previous and auth['entry_restart_index_sha256']==f.P.sha(pointer)


def test_historical_allocations_use_their_own_request_context(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():s.start()
    st=state();auth=s.make_auth('resume_001',f.plan,state=st,restart='d'*64,projection=K.remaining(recommendation(),st))
    s.save_auth(auth)
    with s.installed(),s.using(auth):
        f.S.submit_one(f.out,f.launch,'train',prefix='resume_001',plan=f.plan)
    seen=[]
    def allocation(jobs,launch,**kw):
        phase=next(iter(jobs.values()));argv=f.S.request(f.out,launch,phase,plan=f.plan)
        seen.append((next(iter(jobs)),next(x for x in argv if x.startswith('--time='))))
        return {job:{'phase':phase} for job in jobs}
    s._allocation=allocation
    with s.installed():s.allocation_identity({'901':'train','905':'train'},f.launch,required_state='RUNNING',plan=f.plan)
    assert seen==[('901','--time=10080'),('905','--time='+str(auth['training_minutes']))]


def test_worker_resume_origin_and_entry_must_match(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():s.start()
    st=state();pointer=f.P.run_directory(f.out)/'restart_index.json'
    f.P.write(pointer,f.P.hashed(dict(latest={'state':st})))
    auth=s.make_auth('resume_001',f.plan,state=st,restart=f.P.sha(pointer),projection=K.remaining(recommendation(),st));s.save_auth(auth)
    f.P.write(f.out/'resume_001_origin.json',f.P.hashed(dict(reviewed=True,production_sha256=f.plan['content_hash'],restart_index_sha256=f.P.sha(pointer))))
    with s.installed(),s.using(auth):f.S.submit_one(f.out,f.launch,'train',prefix='resume_001',plan=f.plan)
    monkeypatch.setenv('EVAXIAL_HALF_ALLOCATION_ENTERING','1')
    assert s.for_job(f.plan,'train','905')==auth
    f.P.write(pointer,f.P.hashed(dict(latest={'state':state(700001,35)})))
    with pytest.raises(ValueError,match='resume checkpoint'):s.for_job(f.plan,'train','905')


def test_checkpointed_pause_requires_current_job_full_payload_and_clean_shutdown(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():s.start()
    run=f.P.run_directory(f.out);pointer=run/'restart_index.json';st=state(7,0)
    f.P.write(pointer,f.P.hashed(dict(latest={'state':st})))
    stop=f.P.hashed(dict(job='901',phase='train',production_sha256=f.plan['content_hash'],
        restart_sha256=f.P.sha(pointer),step=7,controlled=True,reason='allocation_deadline'))
    f.P.write(run/'stops/901.json',stop)
    row={'state':st};audits=[]
    class Store:
        def __init__(self,*a):pass
        def load(self):return row
    monkeypatch.setattr(s,'ctx',SimpleNamespace(port=lambda _:SimpleNamespace(CheckpointStore=Store),
        engine=SimpleNamespace(audit_resume=lambda output,plan,raw:audits.append(raw),train=f.c.engine.train),runtime=f.c.runtime))
    auth=[];monkeypatch.setattr(f.S,'authenticate_worker',lambda *a:auth.append(a))
    with s.installed():
        result=s.stop_check('901')
        assert result['exit_code']==75 and result['complete'] is False and result['authorizes_evaluation'] is False
        assert result['requires_manual_reviewed_resume'] and len(audits)==len(auth)==1
        (run/'loader_failure.json').write_text('{}')
        with pytest.raises(ValueError,match='checkpointed stop'):s.stop_check('901')
        (run/'loader_failure.json').unlink()
        row['state']=state(8,0)
        with pytest.raises(ValueError,match='attempt position'):s.stop_check('901')
        row['state']=st
        monkeypatch.setattr(s.ctx.engine,'audit_resume',lambda *a:(_ for _ in ()).throw(ValueError('invalid scaler/RNG/payload')))
        with pytest.raises(ValueError,match='invalid scaler'):s.stop_check('901')


def test_changed_allocation_authorization_cannot_hide_shortened_or_extended_time(setup):
    f=setup;s=f.session
    with s.installed():s.start()
    auth=f.P.checked(s.auth_path('production'));auth.pop('content_hash');auth['training_minutes']=30
    f.P.write(s.auth_path('production'),f.P.hashed(auth))
    with pytest.raises(ValueError,match='policy/projection'):s.load_auth('production',f.plan)


def test_operator_health_failure_and_failed_tail_repair_block_automatic_work(setup):
    f=setup;s=f.session
    with s.installed():s.start()
    f.clock[0]=K.MAINTENANCE_END_EPOCH+1
    run=f.P.run_directory(f.out);(run/'health_failure.json').parent.mkdir(parents=True,exist_ok=True)
    (run/'health_failure.json').write_text('{}')
    with s.installed():
        with pytest.raises(ValueError,match='Health/loader'):s.resume()
    assert len(f.requests)==4


def test_request_live_limit_and_reserve_checks_do_not_clamp(setup):
    f=setup;s=f.session;plan=f.plan;s.enrollment(plan,create=True)
    auth=s.make_auth('production',plan)
    with s.installed(),s.using(auth):
        with pytest.raises(ValueError,match='live allocation limit'):
            s.request(f.out,dict(f.launch,allocation_limit_hours=100),'train',plan=plan)
        bad=dict(auth,training_minutes=10)
        with s.using(bad),pytest.raises(ValueError,match='checkpoint reserve'):
            s.request(f.out,f.launch,'train',plan=plan)


def test_original_slurm_identity_checks_retain_request_and_resource_checks(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():s.start()
    auth=s.make_auth('resume_001',f.plan,state=state(),restart='d'*64,projection=K.remaining(recommendation(),state()));s.save_auth(auth)
    with s.installed(),s.using(auth):f.S.submit_one(f.out,f.launch,'train',prefix='resume_001',plan=f.plan)
    corrupt=[False];gpu=[2]
    monkeypatch.setattr(f.S,'scheduler_user',lambda:'fixture_owner')
    def account(argv,**kw):
        assert argv[0]=='sacct'
        jobs=next(a.split('=',1)[1] for a in argv if a.startswith('--jobs=')).split(',')
        rows={row['job']:row for _,row in s.production_rows()};lines=[]
        for job in jobs:
            row=rows[job];request=list(row['request'])
            if corrupt[0]:request=[x if not x.startswith('--time=') else '--time=1' for x in request]
            value=lambda prefix:next(x.split('=',1)[1] for x in request if x.startswith(prefix+'='))
            lines.append('|'.join((job,f.c.C.JOB_STEM+'_'+row['phase'],'fixture_owner','fixture','tier3','RUNNING',
                f'cpu=8,mem=128G,node=1,gres/gpu={gpu[0]},gres/gpu:a100={gpu[0]}','0:0',shlex.join(request),
                value('--output'),value('--error'),'fixture')))
        return '\n'.join(lines)
    monkeypatch.setattr(f.S,'command',account)
    with s.installed():
        assert set(s.allocation_identity({'901':'train','905':'train'},f.launch,required_state='RUNNING',plan=f.plan))=={'901','905'}
        corrupt[0]=True
        with pytest.raises(ValueError,match='allocation command'):s.allocation_identity({'901':'train'},f.launch,required_state='RUNNING',plan=f.plan)
        corrupt[0]=False;gpu[0]=4
        with pytest.raises(ValueError,match='requested A100 count'):s.allocation_identity({'901':'train'},f.launch,required_state='RUNNING',plan=f.plan)


def test_worker_delegates_incomplete_completion_to_original_gate(setup,monkeypatch):
    from part_ev_axial_half_sporc_allocation import cli
    f=setup;s=f.session
    with s.installed():s.start()
    monkeypatch.setattr(source,'original',lambda *a,**kw:f.c)
    monkeypatch.setattr(cli,'__file__',str(f.out/'manual_allocation/source/part_ev_axial_half_sporc_allocation/cli.py'))
    monkeypatch.setattr(f.P,'load_production',lambda *a,**kw:f.plan)
    monkeypatch.setattr(f.S,'authenticate_worker',lambda *a,**kw:None)
    monkeypatch.setenv('SLURM_JOB_ID','902');monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    with pytest.raises(FileNotFoundError,match='training_complete'):
        cli.worker(['--output',str(f.out),'--phase','complete'])
    assert not (f.out/'production/reports/report.json').exists()


def test_cutoff_and_latest_start_leave_full_calendar_day():
    from datetime import datetime,timezone,timedelta
    eastern=timezone(timedelta(hours=-5))
    assert K.FIRST_MINUTES==7*24*60
    assert datetime.fromtimestamp(K.FIRST_DEADLINE_EPOCH,eastern).isoformat()=='2027-01-04T08:00:00-05:00'
    assert datetime.fromtimestamp(K.LATEST_START_EPOCH,eastern).isoformat()=='2026-12-28T08:00:00-05:00'
    maintenance=datetime(2027,1,5,8,tzinfo=eastern).timestamp()
    assert maintenance-K.FIRST_DEADLINE_EPOCH==86400
    K.initial_window(K.LATEST_START_EPOCH)
    with pytest.raises(ValueError,match='must start by'):K.initial_window(K.LATEST_START_EPOCH+1)


def test_late_initial_submission_blocks_but_historical_requests_remain_auditable(setup):
    f=setup;f.clock[0]=K.LATEST_START_EPOCH+1
    with f.session.installed(),pytest.raises(ValueError,match='must start by'):f.session.start()
    assert not f.requests and not (f.out/'production.json').exists()
    f.clock[0]=K.LATEST_START_EPOCH-10
    with f.session.installed():f.session.start()
    f.clock[0]=K.MAINTENANCE_END_EPOCH+1
    with f.session.installed():
        assert f.session.start()['status']=='already_submitted'
        f.session.audit_requests(f.plan)
    assert len(f.requests)==4


def test_resume_waits_until_maintenance_end_and_never_submits_automatically(setup):
    f=setup
    with f.session.installed():f.session.start()
    f.clock[0]=K.MAINTENANCE_END_EPOCH-1
    with f.session.installed(),pytest.raises(ValueError,match='maintenance end'):f.session.resume()
    assert len(f.requests)==4
    K.resume_window(K.MAINTENANCE_END_EPOCH)


@pytest.mark.parametrize('remaining,expected',[(10000,9100),(900,0),(-10,0)])
def test_absolute_worker_deadline_keeps_shutdown_reserve(remaining,expected):
    assert K.worker_deadline(float('inf'),900,wall=K.FIRST_DEADLINE_EPOCH-remaining,monotonic=500)==500+expected
    assert K.worker_deadline(100,900,wall=K.FIRST_DEADLINE_EPOCH-10000,monotonic=500)==100


@pytest.mark.parametrize('current',[float('nan'),float('-inf')])
def test_invalid_existing_deadline_cannot_disable_safety_stop(current):
    with pytest.raises(ValueError,match='Actual clock'):K.worker_deadline(current,900,wall=K.FIRST_DEADLINE_EPOCH-10000,monotonic=500)


def test_engine_deadline_hook_scopes_first_allocation_and_restores_on_error(setup,monkeypatch):
    f=setup;engine=f.c.engine;runtime=f.c.runtime;seen=[]
    def train(output,plan,*args,**kwargs):
        seen.append(runtime.DEADLINE)
        raise RuntimeError('deliberate engine exit')
    monkeypatch.setattr(engine,'train',train)
    monkeypatch.setattr(K,'worker_deadline',lambda current,margin:min(current,123.))
    monkeypatch.setattr(runtime,'DEADLINE',999.);environment=f.S.environment;before_tz=os.environ.get('TZ')
    with pytest.raises(RuntimeError),f.session.installed(),f.session.using({'prefix':'production'}):
        assert f.S.environment()['TZ']==K.TIMEZONE
        engine.train(f.out,f.plan,None,0,2)
    assert seen==[123.] and runtime.DEADLINE==999.
    assert engine.train is train and f.S.environment is environment and os.environ.get('TZ')==before_tz
    with pytest.raises(RuntimeError),f.session.installed(),f.session.using({'prefix':'resume_001'}):engine.train(f.out,f.plan,None,0,2)
    assert seen==[123.,999.] and runtime.DEADLINE==999.


def test_deadline_is_bound_in_allocation_authority(setup):
    f=setup
    with f.session.installed():f.session.start()
    auth=f.P.checked(f.session.auth_path('production'));auth.pop('content_hash')
    auth['training_deadline']='2027-01-05T08:00:00'
    f.P.write(f.session.auth_path('production'),f.P.hashed(auth))
    with pytest.raises(ValueError,match='policy/projection'):f.session.load_auth('production',f.plan)


@pytest.mark.parametrize('observed',['','ReservationName=jchits_118 StartTime=2027-01-05T13:00:00 EndTime=2027-01-06T01:00:00'])
def test_changed_or_differently_zoned_maintenance_blocks_submission(setup,monkeypatch,observed):
    f=setup;original=f.S.command
    monkeypatch.setattr(f.S,'command',lambda args,**kw:observed if args[0]=='scontrol' else original(args,**kw))
    with f.session.installed(),pytest.raises(ValueError,match='reservation/timezone'):f.session.start()
    assert not f.requests and not (f.out/'production.json').exists()


def test_twenty_day_continuation_can_be_partial_without_shortening_remaining_work(setup,monkeypatch):
    f=setup;s=f.session
    with s.installed():s.start()
    f.clock[0]=K.MAINTENANCE_END_EPOCH+1
    early=state(1000,0);pointer=f.P.run_directory(f.out)/'restart_index.json'
    f.P.write(pointer,f.P.hashed(dict(latest={'state':early})))
    for job in f.states:f.states[job]='FAILED'
    def resume(output,*,use_previous=False):
        projected=f.T.recovery_feasibility(f.plan,early)
        assert projected['required_minutes']>28800 and projected['requested_minutes']==28800 and projected['partial_allocation']
        f.P.write(f.out/'resume_001_origin.json',f.P.hashed(dict(reviewed=True,production_sha256=f.plan['content_hash'],
            first_phase='train',restart_index_sha256=f.P.sha(pointer),old_jobs=list(f.states))))
        return dict(jobs={'train':f.S.submit_one(f.out,f.launch,'train',prefix='resume_001',plan=f.plan)})
    monkeypatch.setattr(f.S,'resume',resume)
    with s.installed():
        s.resume();auth=s.load_auth('resume_001',f.plan)
        assert auth['training_minutes']==28800 and auth['recovery_projection']['required_minutes']>28800
        assert '--time=28800' in f.requests[-1]
        s.audit_requests(f.plan)
    assert f.plan['recommendation']['train_allocations_minutes']==[39254]


def test_per_job_cap_and_original_live_limit_are_both_enforced(setup):
    f=setup;s=f.session;s.enrollment(f.plan,create=True)
    initial=s.make_auth('production',f.plan)
    with s.installed(),s.using(dict(initial,training_minutes=10081)),pytest.raises(ValueError,match='seven/twenty'):
        s.request(f.out,f.launch,'train',plan=f.plan)
    later=s.make_auth('resume_001',f.plan,state=state(),restart='d'*64,projection=K.remaining(recommendation(),state()))
    with s.installed(),s.using(dict(later,training_minutes=28801)),pytest.raises(ValueError,match='seven/twenty'):
        s.request(f.out,f.launch,'train',plan=f.plan)
    with s.installed(),s.using(dict(later,training_minutes=28800)),pytest.raises(ValueError,match='live allocation limit'):
        s.request(f.out,dict(f.launch,allocation_limit_hours=400),'train',plan=f.plan)


def test_temporary_admission_and_runtime_hooks_restore_on_exception(setup):
    f=setup;s=f.session;before=(f.P.production_spec,f.S.request,f.S.submit_one,f.T.recovery_feasibility)
    with pytest.raises(RuntimeError),s.installed():
        assert f.P.production_spec(f.out)==f.plan
        raise RuntimeError('test context exit')
    assert (f.P.production_spec,f.S.request,f.S.submit_one,f.T.recovery_feasibility)==before
