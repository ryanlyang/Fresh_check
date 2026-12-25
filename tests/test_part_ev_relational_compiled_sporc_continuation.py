from copy import deepcopy
import math
import os
import shlex
import pytest
from part_ev_relational_compiled_sporc import continuation as C,submission as S,protocol as P
from part_ev_relational_compiled_sporc.config import TASK


def measured(tau=.1):
    return (dict(training=dict(windows=[dict(seconds=1000*tau,steps=1000)]),
                 stress=dict(seconds=40*tau,measured_steps=40)),
            dict(seconds=2.,metric_seconds=.2),dict(restart_seconds=.5,weights_seconds=.2,weights_load_seconds=.1),
            5.,dict(train_seconds_per_batch=.001,val_seconds_per_batch=.002),10.,
            dict(processing_seconds=1.,write_seconds=.2,read_seconds=.1))


def recommendation(*,tau=.1,ceiling=480,allocation=480):
    return C.recommend(*measured(tau),dict(max_train_hours=ceiling,max_evaluate_hours=24,
        allocation_limit_hours=allocation),audit_seconds=3.)


def test_single_and_segmented_cost_include_increasing_both_stream_replay_and_full_exposure():
    single=recommendation();assert single['segments']==1 and single['continuation_attempt_boundaries']==[0,1000000]
    segmented=recommendation(allocation=10)
    assert 1<segmented['segments']<=9
    assert all(m<=600 for m in segmented['train_allocations_minutes'])
    b=segmented['continuation_attempt_boundaries'];assert b[0]==0 and b[-1]==1000000
    assert sum(y-x for x,y in zip(b,b[1:]))==1000000
    assert segmented['replay_seconds']==[x*.001+(x//20000*2500)*.002 for x in b[:-1]]
    assert segmented['train_seconds']>single['train_seconds']
    assert segmented['interrupted_validation_allowance_seconds']==20*(segmented['segments']-1)


def test_cost_ceiling_fails_closed_and_large_requests_are_never_clamped():
    with pytest.raises(ValueError,match='infeasible'):recommendation(ceiling=1,allocation=1)
    slow=recommendation(tau=2.,ceiling=960,allocation=480)
    assert slow['train_hours']>480 and max(slow['train_allocations_minutes'])<=480*60
    with pytest.raises(ValueError):recommendation(tau=10.,ceiling=960,allocation=1)
    with pytest.raises(ValueError,match='ceilings'):recommendation(ceiling=961,allocation=480)
    with pytest.raises(ValueError,match='ceilings'):recommendation(ceiling=960,allocation=481)


def test_serial_chain_has_one_trajectory_and_full_completion_before_evaluation():
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=recommendation(allocation=10)))
    order=C.production_order(plan)
    assert order[-3:]==['complete','evaluate','report']
    assert len(order)==plan['recommendation']['segments']+3
    assert order[0]=='train_000' and order[-4].startswith('train_')


def test_five_day_jobs_preserve_longer_full_training_and_can_be_shorter():
    # Pure cost/controller arithmetic, not measured GH200 performance evidence.
    single=recommendation(tau=.1,allocation=120)
    assert single['segments']==1 and single['train_allocations_minutes'][0]<7200
    continued=recommendation(tau=1.,allocation=120)
    assert continued['train_hours']>120 and 1<continued['segments']<=9
    assert all(minutes<=7200 for minutes in continued['train_allocations_minutes'])
    assert continued['continuation_attempt_boundaries'][0]==0 and continued['continuation_attempt_boundaries'][-1]==1000000
    assert sum(b//20000-a//20000 for a,b in zip(continued['continuation_attempt_boundaries'],
        continued['continuation_attempt_boundaries'][1:]))==50
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=continued))
    assert C.production_order(plan)[-3:]==['complete','evaluate','report']


def test_actual_owned_accounting_identity_and_queued_dispatch_guard(tmp_path,monkeypatch):
    launch=dict(content_hash='a'*64,account='reu-aisocial',output=str(tmp_path),python='/existing/python',auto_production=True)
    counter=[]
    monkeypatch.setattr(S,'command',lambda argv,**kw:str(100+len(counter)) if not counter.append(argv) else '')
    previous=None
    for phase in ('prepare','benchmark','summary','dispatch'):
        dependency=None if previous is None else ('afterany:' if phase=='summary' else 'afterok:')+previous
        previous=S.submit_one(tmp_path,launch,phase,prefix='pipeline',dependency=dependency)
    rows=S.journal(tmp_path,'pipeline');monkeypatch.setattr(S,'scheduler_user',lambda:'fixture_user')
    def accounting(phases,state='COMPLETED'):
        lines=[]
        for row in rows:
            phase=row['phase']
            if phase not in phases:continue
            name='evrelcompiled_sporc_'+phase;job=row['job']
            tres={'benchmark':'cpu=8,node=1,mem=128G,gres/gpu=2,gres/gpu:a100=2',
                  'prepare':'cpu=8,node=1,mem=64G','dispatch':'cpu=2,node=1,mem=4G'}[phase]
            lines.append('|'.join([job,name,'fixture_user',launch['account'],'tier3',state,tres,'0:0',
                shlex.join(row['request']),str(tmp_path/f'logs/{name}_{job}.out'),str(tmp_path/f'logs/{name}_{job}.err')]))
        return '\n'.join(lines)
    raw=accounting({'prepare','benchmark'});monkeypatch.setattr(S,'command',lambda *a,**kw:raw)
    jobs={r['job']:r['phase'] for r in rows[:2]}
    assert set(S.allocation_identity(jobs,launch))==set(jobs)
    for old,new in [('COMPLETED','FAILED'),('0:0','1:0'),('fixture_user','other'),('mem=128G','mem=64G'),
                    ('gres/gpu:a100=2','gres/gpu:gh200=2'),('afterok:','afterany:')]:
        monkeypatch.setattr(S,'command',lambda *a,txt=raw.replace(old,new),**kw:txt)
        with pytest.raises(ValueError):S.allocation_identity(jobs,launch)
    monkeypatch.setenv('SLURM_JOB_ID',rows[-1]['job']);active=accounting({'dispatch'},'RUNNING')
    monkeypatch.setattr(S,'command',lambda *a,**kw:active)
    assert S.authenticate_dispatch(tmp_path,launch)
    monkeypatch.setenv('SLURM_JOB_ID','999')
    with pytest.raises(ValueError,match='queued allocation'):S.authenticate_dispatch(tmp_path,launch)


def test_segment_requires_owned_deliberate_checkpointed_stop(tmp_path,monkeypatch):
    launch=dict(content_hash='a'*64,account='fixture_account',output=str(tmp_path),python='/existing/python')
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=dict(
        train_allocations_minutes=[120,120],continuation_attempt_boundaries=[0,500000,1000000])))
    calls=[]
    def submit(*a,**kw):calls.append(a);return str(100+len(calls))
    monkeypatch.setattr(S,'command',submit)
    S.submit_one(tmp_path,launch,'train_000',prefix='production',plan=plan)
    S.submit_one(tmp_path,launch,'train_001',prefix='production',plan=plan,dependency='afterany:101')
    monkeypatch.setenv('SLURM_JOB_ID','102');monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(S,'scheduler_user',lambda:'fixture_user')
    run=P.run_directory(tmp_path);P.write(run/'restart_index.json',P.hashed(dict(fixture='stop_identity_only')))
    stop=P.hashed(dict(job='101',phase='train_000',production_sha256=plan['content_hash'],controlled=True,
                       restart_sha256=P.sha(run/'restart_index.json')))
    P.write(run/'stops/101.json',stop)
    good='101|fixture_user|fixture_account|evrelcompiled_sporc_train_000|FAILED|75:0'
    monkeypatch.setattr(S,'command',lambda *a,**kw:good)
    assert S.enter_segment(tmp_path,plan,'train_001')==1000000
    for bad in (good.replace('75:0','1:0'),good.replace('FAILED','CANCELLED'),good.replace('fixture_user','other')):
        monkeypatch.setattr(S,'command',lambda *a,txt=bad,**kw:txt)
        with pytest.raises(ValueError):S.enter_segment(tmp_path,plan,'train_001')
    changed={k:v for k,v in stop.items() if k!='content_hash'};changed['controlled']=False
    P.write(run/'stops/101.json',P.hashed(changed))
    with pytest.raises(ValueError,match='continuation commit'):S.enter_segment(tmp_path,plan,'train_001')


def test_validation_commit_margin_stop_is_authenticated_with_the_same_budget(tmp_path,monkeypatch):
    from part_ev_relational_compiled_sporc import runtime as R
    import time
    plan=P.hashed(dict(recommendation=dict(validation_seconds=50.,validation_commit_seconds=30.)))
    run=P.run_directory(tmp_path)
    P.write(run/'restart_index.json',P.hashed(dict(latest=dict(state=dict(step=20000,phase='validation_pending',validated_checks=0)))))
    monkeypatch.setenv('SLURM_JOB_ID','123')
    monkeypatch.setattr(R,'ATTEMPT_LIMIT',None,raising=False);monkeypatch.setattr(R,'DEADLINE',time.monotonic()+20.,raising=False)
    S.record_stop(tmp_path,plan,'train')
    stop=P.checked(run/'stops/123.json')
    assert stop['controlled'] is True and stop['reason']=='validation_margin'
