"""Measured-cost/controller fixtures only; no remote submission or GPU proof."""
from copy import deepcopy
import pytest
from scripts import submit_part_ev_relational_template_sporc as CLI
from part_ev_relational_template_sporc import continuation as C,submission as S,protocol as P,evidence as E
from part_ev_relational_template_sporc.config import SCHEMA,PLATFORM,POLICY,TASK,science_hash
from tests.test_part_ev_relational_template_sporc_continuation import measured


def recommend(*,single=True,cap=480,ceiling=480):
    return C.recommend(*measured(1.15),dict(single_training_allocation=single,allocation_limit_hours=cap,
        max_train_hours=ceiling,max_evaluate_hours=24),audit_seconds=3.)


def test_full_recommended_allocation_covers_one_million_attempts_with_margin(tmp_path,monkeypatch):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    args=CLI.parse(['--mode','pipeline','--reviewed','--single-training-allocation','--allocation-hours','480',
        '--output',str(tmp_path/'checkpoints/part_ev_relational_template_sporc/full_run')])
    launch=CLI.proposal(args,inspect_environment=False)
    assert launch['single_training_allocation'] and launch['allocation_limit_hours']==480
    assert launch['max_train_hours']==480 and launch['auto_production']
    rec=recommend();assert rec['segments']==1 and rec['continuation_attempt_boundaries']==[0,1000000]
    assert rec['margin']==1.30 and rec['train_allocations_minutes'][0]*60>=rec['train_seconds']+900
    assert rec['train_allocations_minutes'][0]>120*60 and rec['validation_commit_seconds']>0
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    assert C.production_order(plan)==['train','complete','evaluate','report']
    assert S.enter_segment(tmp_path,plan,'train')==1000000
    request=S.request(tmp_path,dict(launch,account='fixture'),'train',plan=plan)
    assert '--time='+str(rec['train_allocations_minutes'][0]) in request
    assert '--gres=gpu:a100:2' in request and '--signal=B:TERM@900' in request
    assert recommend(single=False,cap=120)['segments']>1


@pytest.mark.parametrize('cap,ceiling',[(120,480),(480,120)])
def test_single_mode_fails_without_splitting_or_increasing_reviewed_cost(cap,ceiling):
    with pytest.raises(ValueError,match='infeasible in one.*no segmented fallback'):
        recommend(cap=cap,ceiling=ceiling)


@pytest.mark.parametrize('mode',['status','review','resume','dispatch','repair','reconcile'])
def test_recovery_cannot_replace_the_frozen_single_allocation_choice(mode):
    with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--reviewed','--single-training-allocation','--output','x'])


@pytest.mark.parametrize('choice',[None,0,1,'yes'])
def test_single_mode_rejects_non_boolean_authority(choice):
    with pytest.raises(ValueError,match='must be boolean'):
        C.recommend(*measured(),dict(single_training_allocation=choice,allocation_limit_hours=480,
            max_train_hours=480,max_evaluate_hours=24),audit_seconds=3.)


def test_launch_preserves_legacy_absence_but_rejects_malformed_new_choice(tmp_path):
    output=tmp_path/'checkpoints/part_ev_relational_template_sporc/metadata';source=output/'source';source.mkdir(parents=True)
    (source/'fixture.py').write_text('# synthetic source metadata only\n')
    P.write(output/'source_manifest.json',P.inventory(source))
    row=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),repo=str(tmp_path),
        platform='sporc',resources=PLATFORM,policy=POLICY,tasks=[TASK],source_sha256=P.verify_snapshot(output),
        storage_policy='owned_remaining_plus_reserve_v1',auto_production=True,max_train_hours=480,max_evaluate_hours=24)
    for extra in ({},{'single_training_allocation':False},{'single_training_allocation':True}):
        P.write(output/'launch.json',P.hashed(dict(row,**extra)));P.load_launch(output)
    P.write(output/'launch.json',P.hashed(dict(row,single_training_allocation=1)))
    with pytest.raises(ValueError,match='single-training-allocation'):P.load_launch(output)


@pytest.mark.parametrize('fault',['segments','boundaries','missing_minutes','two_allocations','wrong_phase'])
def test_single_request_refuses_segmented_or_incomplete_authority(tmp_path,fault):
    rec=recommend();phase='train'
    if fault=='segments':rec['segments']=2
    elif fault=='boundaries':rec['continuation_attempt_boundaries']=[0,250000]
    elif fault=='missing_minutes':rec.pop('train_allocations_minutes')
    elif fault=='two_allocations':rec['train_allocations_minutes']*=2
    else:phase='train_000'
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    with pytest.raises(ValueError,match='forbids segmented or incomplete'):
        S.request(tmp_path,dict(single_training_allocation=True,account='fixture',allocation_limit_hours=480),phase,plan=plan)


def test_summary_reconstructs_single_choice_after_validation_and_rejects_bad_evidence(monkeypatch):
    timing,v,io,cold,replay,metric,finite=measured(1.15)
    io['load_seconds']=.5
    timing['stress']['windows']=[dict(steps=40,seconds=timing['stress']['seconds'])]
    m=dict(training=[timing['training'],deepcopy(timing['training'])],stress=[timing['stress'],deepcopy(timing['stress'])],
        pathological=[{'seam_tails':deepcopy(timing['stress'])} for _ in range(2)],
        validation=v,io=io,cold_start_seconds=cold,replay_timing=replay,finite_file=finite)
    calls=[]
    monkeypatch.setattr(E,'validate',lambda *a,**kw:calls.append('validated') or m)
    row=dict(complete=True,checks={'metrics':{'seconds':metric}},admission_audit_seconds=3.)
    launch=dict(single_training_allocation=True,max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=120)
    assert not E.summarize(row,{},launch)['passed']
    result=E.summarize(row,{},dict(launch,allocation_limit_hours=480))
    assert result['passed'] and result['recommendation']['segments']==1 and calls==['validated','validated']
    def invalid(*a,**kw):raise ValueError('missing or unhealthy raw benchmark')
    monkeypatch.setattr(E,'validate',invalid)
    rejected=E.summarize(row,{},dict(launch,allocation_limit_hours=480))
    assert not rejected['passed'] and not rejected['authorizes_training'] and rejected['recommendation'] is None


def test_live_limit_can_block_full_training_but_never_shorten_its_request(monkeypatch,tmp_path):
    launch=dict(single_training_allocation=True,allocation_limit_hours=480,account='fixture')
    monkeypatch.setattr(S,'command',lambda *a,**kw:'PartitionName=tier3 State=UP MaxTime=5-00:00:00')
    assert S.allocation_limit(launch)==120
    with pytest.raises(ValueError,match='infeasible in one'):recommend(cap=S.allocation_limit(launch))
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=recommend()))
    request=S.request(tmp_path,launch,'train',plan=plan)
    with pytest.raises(ValueError,match='live partition limit'):S.check_partition(launch,[request])
    monkeypatch.setattr(S,'command',lambda *a,**kw:'PartitionName=tier3 State=UP MaxTime=20-00:00:00')
    S.check_partition(launch,[request])
    assert '--time='+str(plan['recommendation']['train_allocations_minutes'][0]) in request


def test_initial_dispatch_automatically_submits_exactly_one_full_training_root(tmp_path,monkeypatch):
    launch=dict(content_hash='a'*64,account='fixture',python='/existing/python',auto_production=True,
        output=str(tmp_path),single_training_allocation=True,allocation_limit_hours=480)
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=recommend()))
    calls=[];authenticated=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:authenticated.append('queued_dispatch'))
    def fake(argv,**kw):calls.append(argv);return str(500+len(calls))
    monkeypatch.setattr(S,'command',fake)
    S.finish_pipeline(tmp_path,launch)
    assert [r[-1] for r in calls]==['prepare','benchmark','summary','dispatch']
    assert '--dependency=afterok:503' in calls[-1]
    assert S.dispatch(tmp_path)['status']=='submitted' and authenticated==['queued_dispatch']
    assert [r[-1] for r in calls[4:]]==['train','complete','evaluate','report']
    assert '--time='+str(plan['recommendation']['train_allocations_minutes'][0]) in calls[4]
    assert '--dependency=afterany:505' in calls[5] and '--dependency=afterok:506' in calls[6]
    assert S.dispatch(tmp_path)['status']=='already_submitted' and len(calls)==8
