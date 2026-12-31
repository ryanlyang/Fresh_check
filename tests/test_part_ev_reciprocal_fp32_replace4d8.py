"""Exact pending cancellation/replacement; no real scheduler or dataset access."""
from copy import deepcopy
from pathlib import Path
import os
import shlex
import pytest
from tests.test_part_ev_reciprocal_fp32_retry5d import retry as five_day_setup,recommendation,state
from tests.test_part_ev_reciprocal_fp32_manual_allocation import setup
from part_ev_reciprocal_v2_fp32_sporc_retry5d import source as PS
from part_ev_reciprocal_v2_fp32_sporc_allocation import policy as HK
from part_ev_reciprocal_v2_fp32_sporc_retry4d8 import policy as K,source,cancel,controller
from part_ev_reciprocal_v2_fp32_sporc_retry4d8.controller import Session,PHASES

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def replacement(five_day_setup,monkeypatch):
    f=five_day_setup;command=f.S.command;ids=iter(K.OLD_JOBS.values())
    def submit_previous(argv,**kw):
        result=command(argv,**kw)
        return next(ids) if argv[0]=='sbatch' else result
    monkeypatch.setattr(f.S,'command',submit_previous)
    with f.session.installed():f.session.start()
    names=['production.json','production/campaign.json','production_submissions.json',
        'resume_001_submissions.json','resume_001_origin.json',
        'manual_allocation_114h/authority.json','manual_allocation_114h/production.json',
        'manual_allocation_retry5d/authority.json','manual_allocation_retry5d/resume_001.json',
        'manual_allocation_retry5d/never_started.json']
    before={n:(f.out/n).read_bytes() for n in names}
    files={n:PS.sha(ROOT/n) for n in PS.FILES}
    monkeypatch.setattr(PS,'verify',lambda *a:dict(content_hash='d'*64,files=files))
    monkeypatch.setattr(source,'verify',lambda *a:dict(content_hash='e'*64,files=files))
    monkeypatch.setattr(cancel.os,'getuid',lambda:123,raising=False)
    for row in f.S.journal(f.out,K.PREVIOUS_PREFIX):
        job=row['job'];phase=row['phase'];f.states[job]='PENDING'
        f.accounting[job]=[job,f.c.C.JOB_STEM+'_'+phase,'fixture','fixture','tier3','PENDING',
            '0:0','None','None','0','',shlex.join(row['request']),
            str(f.out/f'logs/{f.c.C.JOB_STEM}_{phase}_{job}.out'),
            str(f.out/f'logs/{f.c.C.JOB_STEM}_{phase}_{job}.err'),'fixture']
    calls=[];held=set();cancelled=set();faults={};count=[330000]
    def external(argv,**kw):
        calls.append(list(argv))
        if argv[0]=='sacct':
            assert kw['env']['TZ']==K.TIMEZONE
            selected=next(x.split('=',1)[1] for x in argv if x.startswith('--jobs=')).split(',')
            return '\n'.join('|'.join(f.accounting[j]) for j in selected if j in f.accounting)
        if argv[:3]==['scontrol','show','job']:
            job=argv[3];row=next(r for r in f.S.journal(f.out,K.PREVIOUS_PREFIX) if r['job']==job)
            name=f.c.C.JOB_STEM+'_'+row['phase']
            fields=dict(JobId=job,JobName=name,UserId='fixture(123)',Account='fixture',QOS='fixture',
                Partition='tier3',JobState='PENDING',RunTime='00:00:00',Restarts='0',
                Reason='JobHeldUser' if job in held else 'Priority',StartTime='Unknown',
                SubmitLine=shlex.join(row['request']),StdOut=str(f.out/f'logs/{name}_{job}.out'),
                StdErr=str(f.out/f'logs/{name}_{job}.err'))
            fields.update({k:v for k,v in faults.items() if k not in ('after_hold','after_cancel','unknown_ack')})
            return ' '.join(k+'='+v for k,v in fields.items())
        if argv[:2]==['scontrol','hold']:
            held.update(argv[2:]);faults.update(faults.get('after_hold',{}));return ''
        if argv[0]=='scancel':
            assert argv[1]=='--state=PENDING'
            for job in argv[2:]:
                cancelled.add(job);f.states[job]='CANCELLED';a=f.accounting[job]
                a[5]='CANCELLED';a[8]='2026-12-31T00:00:00'
            for column,value in faults.get('after_cancel',{}).items():f.accounting[K.OLD_JOBS['train']][column]=value
            return ''
        if argv[0]=='sbatch':
            assert cancelled==set(K.OLD_JOBS.values())
            assert kw['env']['TZ']==K.TIMEZONE
            f.requests.append(list(argv));count[0]+=1;job=str(count[0]);f.states[job]='PENDING'
            return 'unknown acknowledgement' if faults.get('unknown_ack') else job
        return command(argv,**kw)
    monkeypatch.setattr(f.S,'command',external)
    clock=[K.LATEST_START_EPOCH-3600];monkeypatch.setattr(K,'wall_time',lambda:clock[0])
    f.session=Session(f.out,f.c);f.before=before;f.calls=calls;f.held=held;f.cancelled=cancelled;f.faults=faults;f.clock=clock
    f.requests.clear();f.preflights.clear();f.environments.clear()
    return f


def test_replace_holds_rechecks_cancels_confirms_then_queues_104_hours(replacement):
    f=replacement;s=f.session
    with s.installed():
        result=s.replace();assert result['status']=='replaced' and list(result['jobs'])==list(PHASES)
        assert '--time=6240' in f.requests[0] and '--deadline=2027-01-05T08:00:00' in f.requests[0]
        assert '--gres=gpu:a100:2' in f.requests[0] and '--signal=B:TERM@900' in f.requests[0]
        assert '--dependency=afterany:'+result['jobs']['train'] in f.requests[1]
        assert '--dependency=afterok:'+result['jobs']['complete'] in f.requests[2]
        assert '--time=213' in f.requests[2]
        assert '/manual_allocation_retry4d8/source/' in Path(f.requests[0][-3]).as_posix()
        assert ['scontrol','hold',*K.OLD_JOBS.values()] in f.calls
        assert ['scancel','--state=PENDING',*reversed(K.OLD_JOBS.values())] in f.calls
        assert next(i for i,r in enumerate(f.calls) if r[0]=='scancel')<next(i for i,r in enumerate(f.calls) if r[0]=='sbatch')
        assert s.load_auth('production',f.plan)['training_minutes']==6840
        assert s.load_auth('resume_001',f.plan)['training_minutes']==7200
        assert s.load_auth('resume_002',f.plan)['training_minutes']==6240
        s.audit_requests(f.plan)
        f.clock[0]=K.LATEST_START_EPOCH+1
        assert s.replace()['status']=='already_submitted'
    assert f.held==f.cancelled==set(K.OLD_JOBS.values()) and len(f.requests)==4
    assert f.before=={n:(f.out/n).read_bytes() for n in f.before}
    assert f.plan['recommendation']['train_allocations_minutes']==[13240]
    actions=[r['action'] for r in f.P.checked(s.directory/'replacement.json')['events']]
    assert actions==['hold_intent','cancel_intent','cancelled_confirmed','replacement_submitted']


@pytest.mark.parametrize('key,value',[('JobState','RUNNING'),('RunTime','00:00:01'),('Restarts','1'),
    ('UserId','other(999)'),('Account','foreign'),('QOS','other'),('SubmitLine','sbatch fake'),('StdOut','/foreign')])
def test_changed_or_started_jobs_never_held_cancelled_or_replaced(replacement,key,value):
    f=replacement;f.faults[key]=value
    with f.session.installed(),pytest.raises(ValueError):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


def test_started_race_after_hold_prevents_cancellation_and_never_releases_holds(replacement):
    f=replacement;f.faults['after_hold']={'JobState':'RUNNING'}
    with f.session.installed(),pytest.raises(RuntimeError,match='partial'):f.session.replace()
    assert f.held==set(K.OLD_JOBS.values()) and not f.cancelled and not f.requests
    assert not any(r[:2]==['scontrol','release'] for r in f.calls)


@pytest.mark.parametrize('artifact',['restart_index.json','continuations.json','restart/state.pt','health_failure.json','selected/weights.pt','training_complete.json'])
def test_any_progress_blocks_cancellation_and_reset(replacement,artifact):
    f=replacement;p=f.P.run_directory(f.out)/artifact;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('metadata fixture')
    with f.session.installed(),pytest.raises(ValueError,match='progress artifacts'):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


def test_previous_train_stdout_blocks_reset(replacement):
    f=replacement;(f.out/f'logs/{f.c.C.JOB_STEM}_train_22277046.out').write_text('step zero still counts as execution')
    with f.session.installed(),pytest.raises(ValueError,match='stdout'):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


def test_invalid_lock_contents_are_not_treated_as_an_empty_production_directory(replacement):
    f=replacement;p=f.P.run_directory(f.out)/'.training.lock';p.write_bytes(b'not-a-kernel-lock-marker')
    with f.session.installed(),pytest.raises(ValueError,match='training lock'):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


def test_live_nonpending_chain_is_not_cancelled_even_if_scontrol_were_stale(replacement):
    f=replacement;f.states[K.OLD_JOBS['train']]='RUNNING'
    with f.session.installed(),pytest.raises(ValueError,match='not entirely pending'):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


def test_changed_historical_source_blocks_before_any_queue_mutation(replacement,monkeypatch):
    f=replacement
    monkeypatch.setattr(source,'verify',lambda *a:dict(content_hash='e'*64,files={}))
    with f.session.installed(),pytest.raises(ValueError,match='Previous controller dependency'):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


def test_a_different_recorded_chain_is_never_cancelled(replacement):
    f=replacement;path=f.out/'resume_001_submissions.json';rows=f.P.read(path);rows[0]['job']='999999'
    f.P.write(path,rows)
    with f.session.installed(),pytest.raises(ValueError):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


def test_existing_replacement_returns_ids_without_taking_an_active_training_lock(replacement):
    f=replacement;s=f.session
    with s.installed():jobs=s.replace()['jobs']
    with f.P.file_lock(f.P.run_directory(f.out)/'.training.lock',blocking=False),s.installed():
        assert s.replace()['jobs']==jobs
    assert len(f.requests)==4 and sum(r[0]=='scancel' for r in f.calls)==1


def test_changed_duration_policy_blocks_before_cancel(replacement,monkeypatch):
    f=replacement;monkeypatch.setattr(K,'FIRST_MINUTES',7200)
    with f.session.installed(),pytest.raises(ValueError,match='policy changed'):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


@pytest.mark.parametrize('gate',['storage','preflight','raw_admission','late'])
def test_new_request_feasibility_is_checked_before_cancel(replacement,monkeypatch,gate):
    f=replacement
    def reject(*a,**k):raise ValueError('fixture '+gate+' rejected')
    if gate=='storage':monkeypatch.setattr(f.P,'check_storage',reject)
    elif gate=='preflight':monkeypatch.setattr(f.S,'preflight',reject)
    elif gate=='raw_admission':monkeypatch.setattr(f.P,'production_spec',reject)
    else:f.clock[0]=K.LATEST_START_EPOCH+1
    with f.session.installed(),pytest.raises(ValueError):f.session.replace()
    assert not f.held and not f.cancelled and not f.requests


@pytest.mark.parametrize('column,value',[(7,'2026-12-31T00:00:00'),(9,'1'),(10,'cpu=8'),(2,'foreign')])
def test_terminal_accounting_must_prove_no_training_execution_before_new_submit(replacement,column,value):
    f=replacement;f.faults['after_cancel']={column:value}
    with f.session.installed(),pytest.raises(RuntimeError):f.session.replace()
    assert f.cancelled==set(K.OLD_JOBS.values()) and not f.requests


def test_uncertain_cancel_does_not_submit_then_explicit_terminal_recheck_can_continue(replacement,monkeypatch):
    f=replacement;real=f.S.job_states
    monkeypatch.setattr(f.S,'job_states',lambda ids:{j:'PENDING' for j in ids})
    monkeypatch.setattr(controller.time,'sleep',lambda _:None)
    with f.session.installed(),pytest.raises(RuntimeError,match='partial'):f.session.replace()
    assert not f.requests and sum(r[0]=='scancel' for r in f.calls)==1
    monkeypatch.setattr(f.S,'job_states',real)
    with f.session.installed():assert f.session.replace()['status']=='replaced'
    assert sum(r[0]=='scancel' for r in f.calls)==1 and len(f.requests)==4


def test_unknown_new_acknowledgement_never_duplicates_training(replacement):
    f=replacement;f.faults['unknown_ack']=True
    with f.session.installed():
        with pytest.raises(ValueError,match='Ambiguous'):f.session.replace()
        with pytest.raises(ValueError,match='Unknown/ambiguous'):f.session.replace()
    assert len(f.requests)==1 and sum(r[0]=='scancel' for r in f.calls)==1


def test_partial_new_tail_can_be_repaired_without_another_train(replacement):
    f=replacement;s=f.session;real=s._submit
    def interrupted(*a,**kw):
        if a[2]=='complete':raise OSError('fixture interruption before intent')
        return real(*a,**kw)
    s._submit=interrupted
    with s.installed(),pytest.raises(OSError):s.replace()
    s._submit=real
    with s.installed():
        with pytest.raises(ValueError,match='Partial replacement'):s.replace()
        assert s.repair('resume_002')['status']=='repaired_tail'
    assert len(f.requests)==4 and sum(r[-1]=='train' for r in f.requests)==1


def test_new_first_entry_and_archived_origin_remain_valid_after_progress(replacement,monkeypatch):
    f=replacement;s=f.session
    with s.installed():job=s.replace()['jobs']['train']
    monkeypatch.setenv('SLURM_JOB_ID',job)
    with s.installed(),s.using(s.load_auth('resume_002',f.plan)):
        assert f.S.enter_segment(f.out,f.plan,'train')==1000000
        engine=f.c.port('engine');engine.continuation_record(f.out,state(0,0),f.plan)
        engine.continuation_record(f.out,state(0,0),f.plan,replay_seconds=0.)
        assert engine.audit_continuations(f.out,f.plan)['sessions'][0]['job']==job
        assert s.load_auth('resume_002',f.plan)['entry_restart_index_sha256'] is None
        s.audit_requests(f.plan)
        with pytest.raises(ValueError,match='progress artifacts'):s.no_progress(f.plan)
    assert not (f.P.run_directory(f.out)/'training_complete.json').exists()


def test_future_resume_uses_real_checkpoint_next_journal_and_measured_remaining_work(replacement,monkeypatch):
    f=replacement;s=f.session
    with s.installed():s.replace()
    monkeypatch.setattr(HK,'wall_time',lambda:K.MAINTENANCE_END_EPOCH+1)
    pointer=f.P.run_directory(f.out)/'restart_index.json';f.P.write(pointer,f.P.hashed(dict(latest={'state':state()})))
    def resume(output,*,use_previous=False):
        f.T.recovery_feasibility(f.plan,state())
        f.P.write(f.out/'resume_003_origin.json',f.P.hashed(dict(reviewed=True,production_sha256=f.plan['content_hash'],
            first_phase='train',restart_index_sha256=f.P.sha(pointer),old_jobs=list(f.states))))
        return f.S.submit_one(output,f.launch,'train',prefix='resume_003',plan=f.plan)
    monkeypatch.setattr(f.S,'resume',resume)
    with s.installed():s.resume();s.audit_requests(f.plan)
    auth=s.load_auth('resume_003',f.plan)
    assert auth['training_minutes']==K.remaining(recommendation(),state())['requested_minutes']
    assert auth['entry_restart_index_sha256']==f.P.sha(pointer)
    assert not any(r.startswith('--deadline') for r in f.requests[-1])


def test_deadline_stays_at_maintenance_and_latest_start_is_january_1_midnight():
    from datetime import datetime,timedelta,timezone
    east=timezone(timedelta(hours=-5))
    assert K.FIRST_MINUTES==6240 and K.FIRST_WALLTIME=='4-08:00:00'
    assert K.FIRST_DEADLINE==K.MAINTENANCE_START=='2027-01-05T08:00:00'
    assert datetime.fromtimestamp(K.LATEST_START_EPOCH,east)==datetime(2027,1,1,0,tzinfo=east)
