"""Scheduling arithmetic and synthetic Slurm transactions, never GPU evidence."""
from copy import deepcopy
import shlex
import pytest
from scripts import submit_part_ev_scalar_vector_sporc as CLI
from scripts import cancel_part_ev_scalar_vector_unstarted_chain as X
from part_ev_scalar_vector_sporc import continuation as C,submission as S,protocol as P,evidence as E
from part_ev_scalar_vector_sporc.config import SCHEMA,PLATFORM,POLICY,TASK,science_hash
from tests.test_part_ev_scalar_vector_sporc_continuation import measured


def recommend(*,single=True,cap=480,ceiling=480):
    return C.recommend(*measured(1.15),dict(single_training_allocation=single,allocation_limit_hours=cap,
        max_train_hours=ceiling,max_evaluate_hours=24),audit_seconds=3.)


def test_explicit_single_allocation_fits_full_work_with_margin_and_no_intermediate_stops(tmp_path,monkeypatch):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    args=CLI.parse(['--mode','pipeline','--reviewed','--single-training-allocation','--allocation-hours','480',
        '--output',str(tmp_path/'checkpoints/part_ev_scalar_vector_sporc/full_run')])
    launch=CLI.proposal(args,inspect_environment=False)
    assert launch['single_training_allocation'] and launch['allocation_limit_hours']==480
    assert launch['max_train_hours']==480
    rec=recommend();assert rec['segments']==1 and rec['continuation_attempt_boundaries']==[0,1000000]
    assert rec['margin']==1.30 and rec['train_allocations_minutes'][0]*60>=rec['train_seconds']+900
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    assert C.production_order(plan)==['train','complete','evaluate','report']
    assert S.enter_segment(tmp_path,plan,'train')==1000000
    request=S.request(tmp_path,dict(launch,account='fixture'), 'train',plan=plan)
    assert '--time='+str(rec['train_allocations_minutes'][0]) in request and '--gres=gpu:a100:2' in request
    assert '--signal=B:TERM@900' in request
    assert recommend(single=False,cap=120)['segments']>1


@pytest.mark.parametrize('cap,ceiling',[(120,480),(480,120)])
def test_single_allocation_fails_instead_of_splitting_or_changing_cost_ceiling(cap,ceiling):
    with pytest.raises(ValueError,match='infeasible in one.*no segmented fallback'):recommend(cap=cap,ceiling=ceiling)


@pytest.mark.parametrize('mode',['status','review','resume','dispatch','repair','reconcile'])
def test_recovery_cannot_silently_replace_frozen_single_allocation_choice(mode):
    with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--reviewed','--single-training-allocation','--output','x'])


@pytest.mark.parametrize('choice',[None,0,1,'yes'])
def test_invalid_single_mode_is_not_truthy_authority(choice):
    with pytest.raises(ValueError,match='must be boolean'):
        C.recommend(*measured(),dict(single_training_allocation=choice,allocation_limit_hours=480,
            max_train_hours=480,max_evaluate_hours=24),audit_seconds=3.)


def test_source_bound_launch_accepts_legacy_absence_and_rejects_invalid_new_flag(tmp_path):
    output=tmp_path/'checkpoints/part_ev_scalar_vector_sporc/metadata';source=output/'source';source.mkdir(parents=True)
    (source/'fixture.py').write_text('# metadata fixture only\n')
    P.write(output/'source_manifest.json',P.inventory(source))
    row=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),repo=str(tmp_path),
        platform='sporc',resources=PLATFORM,policy=POLICY,tasks=[TASK],source_sha256=P.verify_snapshot(output),
        storage_policy='owned_remaining_plus_reserve_v1',auto_production=True,max_train_hours=480,max_evaluate_hours=24)
    for extra in ({},{'single_training_allocation':False},{'single_training_allocation':True}):
        P.write(output/'launch.json',P.hashed(dict(row,**extra)));P.load_launch(output)
    P.write(output/'launch.json',P.hashed(dict(row,single_training_allocation=1)))
    with pytest.raises(ValueError,match='single-training-allocation'):P.load_launch(output)


@pytest.mark.parametrize('fault',['segments','boundaries','missing_minutes','wrong_phase'])
def test_single_mode_request_rejects_segmented_or_incomplete_authority(tmp_path,fault):
    rec=recommend();phase='train'
    if fault=='segments':rec['segments']=2
    elif fault=='boundaries':rec['continuation_attempt_boundaries']=[0,250000]
    elif fault=='missing_minutes':rec.pop('train_allocations_minutes')
    else:phase='train_000'
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    with pytest.raises(ValueError,match='forbids segmented or incomplete'):
        S.request(tmp_path,dict(single_training_allocation=True,account='fixture',allocation_limit_hours=480),phase,plan=plan)


def test_summary_reconstructs_single_mode_from_launch_and_still_validates_first(monkeypatch):
    timing,v,io,cold,replay,metric,finite=measured(1.15)
    timing['stress']['windows']=[dict(steps=40,seconds=timing['stress']['seconds'])]
    m=dict(training=[timing['training'],deepcopy(timing['training'])],stress=[timing['stress'],deepcopy(timing['stress'])],
        validation=v,io=io,cold_start_seconds=cold,replay_timing=replay,finite_file=finite)
    calls=[]
    monkeypatch.setattr(E,'validate',lambda *a,**kw:calls.append('validated') or m)
    row=dict(complete=True,checks={'metrics':{'seconds':metric}},admission_audit_seconds=3.)
    launch=dict(single_training_allocation=True,max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=120)
    assert not E.summarize(row,{},launch)['passed']
    result=E.summarize(row,{},dict(launch,allocation_limit_hours=480))
    assert result['passed'] and result['recommendation']['segments']==1 and calls==['validated','validated']


@pytest.fixture
def pending_chain(tmp_path,monkeypatch):
    root=tmp_path/'repo';output=root/'checkpoints/part_ev_scalar_vector_sporc/old';output.mkdir(parents=True)
    launch=P.hashed(dict(account='fixture',python='/existing/python',auto_production=True,output=str(output),allocation_limit_hours=120))
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],launch_sha256=launch['content_hash'],recommendation=dict(
        segments=2,train_allocations_minutes=[60,60],continuation_attempt_boundaries=[0,500000,1000000],evaluate_hours=1)))
    P.write(output/'production.json',plan);P.write(output/'production/campaign.json',plan)
    monkeypatch.setattr(X,'ROOT',root);monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(X.os,'getuid',lambda:123,raising=False)
    calls=[];held=set();cancelled=set();faults={};counter=100
    def command(argv,**kw):
        nonlocal counter
        calls.append(argv)
        if argv[0]=='sbatch':counter+=1;return str(counter)
        if argv[:2]==['scontrol','hold']:
            held.update(argv[2:])
            if faults.get('after_hold'):faults.update(faults['after_hold'])
            return ''
        if argv[0]=='scancel':cancelled.update(argv[1:]);return ''
        if argv[:3]==['scontrol','show','job']:
            row=next(r for r in S.journal(output,'production') if r['job']==argv[3]);name='evscalarvector_sporc_'+row['phase']
            # Match the real scontrol field ordering from job 22227369:
            # punctuated keys follow Partition/NumTasks, and SubmitLine has
            # further top-level fields after it. These details exposed the bug.
            fields=dict(JobId=row['job'],JobName=name,UserId='fixture(123)',GroupId='fixture(5005)',Account='fixture',
                QOS='fixture_qos',JobState='PENDING',Reason='JobHeldUser' if row['job'] in held else 'Dependency',
                Dependency='(null)',Requeue='0',Restarts='0',BatchFlag='1',ExitCode='0:0',RunTime='00:00:00',
                StartTime='Unknown',Partition='tier3')
            fields.update({'AllocNode:Sid':'submit-host:406499','ReqNodeList':'(null)','NodeList':'','NumTasks':'1',
                'CPUs/Task':'8','ReqB:S:C:T':'0:0:*:*','NtasksPerN:B:S:C':'0:0:*:*'})
            fields.update(Command=row['request'][-3],SubmitLine=shlex.join(row['request']),WorkDir=str(output),
                StdErr=str(output/f'logs/{name}_{row["job"]}.err'),StdIn='/dev/null',
                StdOut=str(output/f'logs/{name}_{row["job"]}.out'),KillOnInvalidDependent='Yes',TresPerNode='gres/gpu:a100:2')
            fields.update({k:v for k,v in faults.items() if k!='after_hold'})
            return ' '.join(k+'='+v for k,v in fields.items())
        pytest.fail('Unexpected scheduler command '+repr(argv))
    monkeypatch.setattr(S,'command',command)
    monkeypatch.setattr(S,'job_states',lambda ids:{j:'CANCELLED' if j in cancelled else 'PENDING' for j in ids})
    previous=None
    for phase in C.production_order(plan):
        dep=None if previous is None else ('afterany:' if phase=='complete' or phase.startswith('train_') else 'afterok:')+previous
        previous=S.submit_one(output,launch,phase,prefix='production',plan=plan,dependency=dep)
    ids=[r['job'] for r in S.journal(output,'production')];calls.clear()
    return output,ids,calls,held,cancelled,faults


def test_cancellation_preview_only_reads_and_explicit_cancel_holds_then_cancels_exact_chain(pending_chain):
    output,ids,calls,held,cancelled,_=pending_chain
    assert X.main(['--campaign',str(output),'--expected-jobs',*ids])==0
    assert not held and not cancelled and all(c[:3]==['scontrol','show','job'] for c in calls)
    result=X.cancel(output,ids)
    assert result['cancelled']==ids and held==cancelled==set(ids) and not result['new_jobs_submitted']
    assert next(c for c in calls if c[:2]==['scontrol','hold'])==['scontrol','hold',*ids]
    assert next(c for c in calls if c[0]=='scancel')==['scancel',*ids]
    assert not any(c[0]=='sbatch' for c in calls)


@pytest.mark.parametrize('key,value',[('JobState','RUNNING'),('RunTime','00:00:01'),('Restarts','1'),
    ('UserId','other(999)'),('Account','foreign'),('JobName','another_campaign'),('SubmitLine','sbatch foreign.sh'),('StdOut','/foreign/log')])
def test_foreign_changed_or_started_jobs_are_not_held_or_cancelled(pending_chain,key,value):
    output,ids,calls,held,cancelled,faults=pending_chain;faults[key]=value
    with pytest.raises(ValueError) as exc:X.cancel(output,ids)
    if key!='StdOut':assert ids[0] in str(exc.value) and key in str(exc.value)
    assert not held and not cancelled


def test_existing_progress_or_wrong_expected_chain_never_cancels(pending_chain):
    output,ids,_,held,cancelled,_=pending_chain
    with pytest.raises(ValueError,match='entire recorded'):X.cancel(output,ids[:-1])
    P.write(output/'production/runs/fixture/restart_index.json',{'fixture':'metadata only'})
    with pytest.raises(ValueError,match='Training progress'):X.cancel(output,ids)
    assert not held and not cancelled


def test_race_after_hold_aborts_without_cancellation_or_automatic_release(pending_chain):
    output,ids,calls,held,cancelled,faults=pending_chain;faults['after_hold']={'JobState':'RUNNING'}
    with pytest.raises(RuntimeError,match='partial; inspect'):X.cancel(output,ids)
    assert held==set(ids) and not cancelled
    assert not any(c[:2]==['scontrol','release'] for c in calls)


def test_uncertain_cancellation_never_retries_or_queues_replacement(pending_chain,monkeypatch):
    output,ids,calls,_,cancelled,_=pending_chain
    monkeypatch.setattr(S,'job_states',lambda values:{j:'PENDING' for j in values})
    monkeypatch.setattr(X.time,'sleep',lambda *_:None)
    with pytest.raises(RuntimeError,match='Replacement not submitted'):X.cancel(output,ids)
    assert cancelled==set(ids) and sum(c[0]=='scancel' for c in calls)==1
    assert not any(c[0]=='sbatch' for c in calls)


def test_real_scontrol_punctuation_boundaries_preserve_full_submit_argv():
    argv=['sbatch','--parsable','--job-name=evscalarvector_sporc_train_000','--account=fixture',
        '--export=ALL','--signal=B:TERM@900','/frozen/worker.sh','/campaign','train_000']
    record=('JobId=22227369 JobName=evscalarvector_sporc_train_000 UserId=fixture(123) '
        'JobState=PENDING Restarts=0 RunTime=00:00:00 Partition=tier3 AllocNode:Sid=submit-host:406499 '
        'ReqNodeList=(null) NodeList= NumTasks=1 CPUs/Task=8 ReqB:S:C:T=0:0:*:* '
        'NtasksPerN:B:S:C=0:0:*:* Command=/frozen/worker.sh SubmitLine='+shlex.join(argv)+
        ' WorkDir=/campaign StdErr=/campaign/job.err StdIn=/dev/null StdOut=/campaign/job.out')
    fields=X.parse_scontrol(record)
    assert fields['Partition']=='tier3' and fields['AllocNode:Sid']=='submit-host:406499'
    assert fields['NumTasks']=='1' and fields['CPUs/Task']=='8' and fields['ReqB:S:C:T']=='0:0:*:*'
    assert fields['NtasksPerN:B:S:C']=='0:0:*:*' and fields['NodeList']==''
    assert fields['WorkDir']=='/campaign' and fields['StdOut']=='/campaign/job.out'
    assert shlex.split(fields['SubmitLine'])==argv


def test_ambiguous_duplicate_scontrol_fields_are_rejected():
    with pytest.raises(ValueError,match='Duplicate Slurm metadata'):
        X.parse_scontrol('JobId=1 Partition=foreign Partition=tier3 JobState=PENDING')
