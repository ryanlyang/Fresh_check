"""Recorded never-started retry; fake scheduler, synthetic metadata, no RC/data."""
from copy import deepcopy
import os
from pathlib import Path
import shlex
import pytest
from tests.test_part_ev_reciprocal_fp32_manual_allocation import setup,recommendation,state
from part_ev_reciprocal_v2_fp32_sporc_allocation import source as HS,policy as HK
from part_ev_reciprocal_v2_fp32_sporc_retry5d import source,policy as K
from part_ev_reciprocal_v2_fp32_sporc_retry5d.controller import Session,PHASES

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def retry(setup,monkeypatch):
    f=setup;old_command=f.S.command;ids=iter(K.OLD_JOBS.values())
    def old_submit(argv,**kw):
        answer=old_command(argv,**kw)
        return next(ids) if argv[0]=='sbatch' else answer
    monkeypatch.setattr(f.S,'command',old_submit)
    with f.session.installed():f.session.start()
    before={n:(f.out/n).read_bytes() for n in ('production.json','production/campaign.json','production_submissions.json','manual_allocation_114h/authority.json','manual_allocation_114h/production.json')}
    old_files={n:HS.sha(ROOT/n) for n in HS.FILES}
    monkeypatch.setattr(HS,'verify',lambda *a:dict(content_hash='c'*64,files=old_files))
    monkeypatch.setattr(source,'verify',lambda *a:dict(content_hash='d'*64,files=old_files))
    monkeypatch.setattr(f.S,'scheduler_user',lambda:'fixture')
    accounting={}
    for row in f.S.journal(f.out,'production'):
        job=row['job'];phase=row['phase']
        accounting[job]=[job,f.c.C.JOB_STEM+'_'+phase,'fixture','fixture','tier3',
            'DEADLINE' if phase=='train' else 'FAILED' if phase=='complete' else 'CANCELLED',
            '1:0','None','2026-12-30T18:00:06','0','',shlex.join(row['request']),
            str(f.out/f'logs/{f.c.C.JOB_STEM}_{phase}_{job}.out'),
            str(f.out/f'logs/{f.c.C.JOB_STEM}_{phase}_{job}.err'),'fixture']
        f.states[job]=accounting[job][5]
    def command(argv,**kw):
        if argv[0]=='sacct':
            assert kw['env']['TZ']==K.TIMEZONE
            return '\n'.join('|'.join(r) for r in accounting.values())+'\n'
        return old_command(argv,**kw)
    monkeypatch.setattr(f.S,'command',command)
    clock=[K.LATEST_START_EPOCH-3600];monkeypatch.setattr(K,'wall_time',lambda:clock[0])
    f.session=Session(f.out,f.c);f.before=before;f.accounting=accounting;f.clock8=clock
    f.requests.clear();f.preflights.clear();f.environments.clear()
    return f


def test_exact_five_days_retains_original_114_hour_authority_and_full_plan(retry):
    f=retry;s=f.session
    with s.installed():
        result=s.start();assert list(result['jobs'])==list(PHASES)
        assert '--time=7200' in f.requests[0]
        assert '--deadline=2027-01-05T08:00:00' in f.requests[0]
        assert '--gres=gpu:a100:2' in f.requests[0] and '--signal=B:TERM@900' in f.requests[0]
        assert not any(x.startswith('--time-min') for r in f.requests for x in r)
        assert all(env['TZ']=='America/New_York' for env in f.environments)
        assert '--dependency=afterany:'+result['jobs']['train'] in f.requests[1]
        assert '--dependency=afterok:'+result['jobs']['complete'] in f.requests[2]
        assert '--time=213' in f.requests[2]
        assert '/manual_allocation_retry5d/source/' in Path(f.requests[0][-3]).as_posix()
        assert s.start()['status']=='already_submitted' and len(f.requests)==4
        s.audit_requests(f.plan)
        assert s.load_auth('production',f.plan)['training_minutes']==6840
        assert s.load_auth('resume_001',f.plan)['entry_restart_index_sha256'] is None
    assert f.plan['recommendation']['train_allocations_minutes']==[13240]
    assert f.before=={n:(f.out/n).read_bytes() for n in f.before}


def test_finish_deadline_is_actual_maintenance_and_queue_window_is_not_an_added_buffer():
    from datetime import datetime,timezone,timedelta
    eastern=timezone(timedelta(hours=-5))
    maintenance=datetime(2027,1,5,8,tzinfo=eastern)
    observed=datetime(2026,12,30,18,19,tzinfo=eastern)
    assert K.FIRST_DEADLINE==K.MAINTENANCE_START=='2027-01-05T08:00:00'
    assert K.FIRST_DEADLINE_EPOCH==maintenance.timestamp()
    assert K.FIRST_MINUTES==5*24*60 and K.FIRST_WALLTIME=='5-00:00:00'
    assert datetime.fromtimestamp(K.LATEST_START_EPOCH,eastern)==datetime(2026,12,31,8,tzinfo=eastern)
    assert K.LATEST_FIRST_START=='2026-12-31T08:00:00'
    assert maintenance-observed==timedelta(days=5,hours=13,minutes=41)
    assert K.LATEST_START_EPOCH-observed.timestamp()==(13*60+41)*60
    K.initial_window(K.LATEST_START_EPOCH)
    with pytest.raises(ValueError,match='actual January 5'):K.initial_window(K.LATEST_START_EPOCH+1)


def test_worker_uses_maintenance_instead_of_importing_the_historical_january_4_cutoff():
    wall=HK.FIRST_DEADLINE_EPOCH+3600
    expected=500+K.FIRST_DEADLINE_EPOCH-wall-900
    assert K.worker_deadline(float('inf'),900,wall=wall,monotonic=500)==expected>500
    assert HK.worker_deadline(float('inf'),900,wall=wall,monotonic=500)==500
    assert K.worker_deadline(100,900,wall=wall,monotonic=500)==100
    assert K.worker_deadline(float('inf'),900,wall=K.FIRST_DEADLINE_EPOCH-899,monotonic=500)==500


@pytest.mark.parametrize('current,margin',[(float('nan'),900),(float('-inf'),900),(float('inf'),899)])
def test_actual_deadline_still_requires_a_valid_clock_and_original_shutdown_reserve(current,margin):
    with pytest.raises(ValueError,match='Actual clock'):
        K.worker_deadline(current,margin,wall=K.FIRST_DEADLINE_EPOCH-10000,monotonic=500)


@pytest.mark.parametrize('column,value',[(5,'FAILED'),(7,'2026-12-30T17:59:59'),(9,'1'),(10,'cpu=8,node=1'),(2,'foreign'),(3,'foreign'),(4,'other'),(14,'other'),(11,'sbatch --time=1'),(13,'/foreign/log')])
def test_never_started_accounting_is_substantive(retry,column,value):
    f=retry;f.accounting[K.OLD_JOBS['train']][column]=value
    with f.session.installed(),pytest.raises(ValueError):f.session.start()
    assert not f.requests


def test_nonterminal_or_missing_old_tail_blocks_retry(retry):
    f=retry;f.accounting[K.OLD_JOBS['evaluate']][5]='PENDING'
    with f.session.installed(),pytest.raises(ValueError,match='terminal'):f.session.start()
    del f.accounting[K.OLD_JOBS['evaluate']]
    with f.session.installed(),pytest.raises(ValueError,match='incomplete'):f.session.start()
    assert not f.requests


@pytest.mark.parametrize('artifact',['restart_index.json','continuations.json','restart/state.pt','health_failure.json','validation/check.json','selected/weights.pt','training_complete.json'])
def test_any_production_artifact_blocks_a_reset(retry,artifact):
    f=retry;path=f.P.run_directory(f.out)/artifact;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('even zero attempts must not reset')
    with f.session.installed(),pytest.raises(ValueError,match='progress artifacts'):f.session.start()
    assert not f.requests


def test_old_training_stdout_blocks_retry(retry):
    f=retry;(f.out/f'logs/{f.c.C.JOB_STEM}_train_22276766.out').write_text('{"step": 0}')
    with f.session.installed(),pytest.raises(ValueError,match='stdout'):f.session.start()


def test_late_window_and_live_limit_are_not_shortened(retry,monkeypatch):
    f=retry;f.clock8[0]=K.LATEST_START_EPOCH+1
    with f.session.installed(),pytest.raises(ValueError,match='five-day'):f.session.start()
    f.clock8[0]-=2;f.launch['allocation_limit_hours']=119
    with f.session.installed(),pytest.raises(ValueError,match='limit|ceiling'):f.session.start()
    assert not f.requests


def test_unknown_acknowledgement_is_not_retried(retry,monkeypatch):
    f=retry;original=f.S.command;calls=[]
    def command(argv,**kw):
        if argv[0]=='sbatch':calls.append(argv);return 'unknown acknowledgment'
        return original(argv,**kw)
    monkeypatch.setattr(f.S,'command',command)
    with f.session.installed():
        with pytest.raises(ValueError,match='Ambiguous'):f.session.start()
        with pytest.raises(ValueError,match='Unknown/ambiguous'):f.session.start()
    assert len(calls)==1


def test_missing_tail_repair_submits_only_tail(retry,monkeypatch):
    f=retry;s=f.session;submit=s._submit
    def interrupted(*a,**kw):
        if a[2]=='complete':raise OSError('interrupted before next intent')
        return submit(*a,**kw)
    monkeypatch.setattr(s,'_submit',interrupted)
    with s.installed(),pytest.raises(OSError):s.start()
    monkeypatch.setattr(s,'_submit',submit)
    with s.installed():assert s.repair('resume_001')['status']=='repaired_tail'
    assert len(f.requests)==4 and sum(r[-1]=='train' for r in f.requests)==1


def test_entry_is_fresh_only_for_this_owned_retry_and_deadline_is_restored(retry,monkeypatch):
    f=retry;s=f.session
    with s.installed():result=s.start()
    monkeypatch.setenv('SLURM_JOB_ID',result['jobs']['train'])
    original_enter=f.S.enter_segment;original_train=f.c.engine.train;seen=[]
    monkeypatch.setattr(f.c.engine,'train',lambda *a,**kw:seen.append(f.c.runtime.DEADLINE))
    monkeypatch.setattr(K,'worker_deadline',lambda current,margin:42.)
    with s.installed(),s.using(s.load_auth('resume_001',f.plan)):
        assert f.S.enter_segment(f.out,f.plan,'train')==1000000
        f.c.engine.train(f.out,f.plan)
        assert seen==[42.]
        monkeypatch.setenv('SLURM_JOB_ID','99999')
        with pytest.raises(ValueError,match='unique'):f.S.enter_segment(f.out,f.plan,'train')
    assert f.S.enter_segment is original_enter
    assert f.c.engine.train is not original_train  # Restored the fixture function present on entry.


def test_raw_admission_and_historical_source_corruption_block(retry,monkeypatch):
    f=retry;monkeypatch.setattr(f.P,'production_spec',lambda *a:(_ for _ in ()).throw(ValueError('raw admission failed')))
    with f.session.installed(),pytest.raises(ValueError,match='raw admission'):f.session.start()
    assert not f.requests


def test_real_checkpoint_resume_uses_next_journal_and_original_projection(retry,monkeypatch):
    f=retry;s=f.session
    with s.installed():s.start()
    monkeypatch.setattr(HK,'wall_time',lambda:K.MAINTENANCE_END_EPOCH+1)
    for job in f.states:f.states[job]='FAILED'
    pointer=f.P.run_directory(f.out)/'restart_index.json';f.P.write(pointer,f.P.hashed(dict(latest={'state':state()})))
    def resume(output,*,use_previous=False):
        projected=f.T.recovery_feasibility(f.plan,state())
        f.P.write(f.out/'resume_002_origin.json',f.P.hashed(dict(reviewed=True,production_sha256=f.plan['content_hash'],
            first_phase='train',restart_index_sha256=f.P.sha(pointer),old_jobs=list(f.states))))
        return f.S.submit_one(output,f.launch,'train',prefix='resume_002',plan=f.plan)
    monkeypatch.setattr(f.S,'resume',resume)
    with s.installed():
        s.resume();auth=s.load_auth('resume_002',f.plan);s.audit_requests(f.plan)
    assert auth['training_minutes']==K.remaining(recommendation(),state())['requested_minutes']
    assert auth['entry_restart_index_sha256']==f.P.sha(pointer)
    assert not any(x.startswith('--deadline') for x in f.requests[-1])


def test_original_full_completion_gate_remains_closed_without_progress(retry):
    f=retry
    with f.session.installed():f.session.start()
    with pytest.raises((ValueError,FileNotFoundError)):f.c.engine.audit_training(f.out,f.plan)
    assert not (f.P.run_directory(f.out)/'training_complete.json').exists()


def test_native_continuation_ledger_accepts_the_first_actual_session_at_zero(retry,monkeypatch):
    f=retry;s=f.session
    with s.installed():jobs=s.start()['jobs']
    monkeypatch.setenv('SLURM_JOB_ID',jobs['train']);engine=f.c.port('engine')
    engine.continuation_record(f.out,state(0,0),f.plan)
    engine.continuation_record(f.out,state(0,0),f.plan,replay_seconds=0.)
    history=engine.audit_continuations(f.out,f.plan)
    assert len(history['sessions'])==1
    assert history['sessions'][0]['job']==jobs['train']
    assert history['sessions'][0]['committed_attempt']==0
    assert history['sessions'][0]['entry_restart_sha256'] is None
    assert history['sessions'][0]['train_batches_replayed']==0
    with pytest.raises(ValueError,match='progress artifacts'):s.no_progress(f.plan)
    assert not (f.P.run_directory(f.out)/'training_complete.json').exists()


def test_changed_historical_dependency_and_scheduler_preflight_block_submission(retry,monkeypatch):
    f=retry;old=source.verify
    monkeypatch.setattr(source,'verify',lambda *a:dict(content_hash='d'*64,files={}))
    with f.session.installed(),pytest.raises(ValueError,match='Historical controller dependency'):f.session.start()
    monkeypatch.setattr(source,'verify',old)
    monkeypatch.setattr(f.S,'preflight',lambda *a,**kw:(_ for _ in ()).throw(ValueError('actual live preflight rejected')))
    with f.session.installed(),pytest.raises(ValueError,match='live preflight'):f.session.start()
    assert not f.requests
