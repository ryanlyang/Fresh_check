"""Full-walltime dispatch is prospective; old frozen continuation stays intact."""
from copy import deepcopy
import pytest
from scripts import submit_part_ev_particle_field_sporc as CLI
from part_ev_particle_field_sporc import continuation as C,submission as S,protocol as P
from part_ev_particle_field_sporc.config import SCHEMA,PLATFORM,POLICY,TASK,science_hash
from tests.test_part_ev_particle_field_sporc_continuation import measured


def recommend(single=True,cap=480):
    return C.recommend(*measured(1.15),dict(single_training_allocation=single,allocation_limit_hours=cap,
        max_train_hours=480,max_evaluate_hours=24),audit_seconds=3.)


def test_full_measured_work_one_request_and_independent_initial_dispatch(tmp_path,monkeypatch):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    args=CLI.parse(['--mode','pipeline','--reviewed','--single-training-allocation','--allocation-hours','480',
        '--output',str(tmp_path/'checkpoints/part_ev_particle_field_sporc/full_run')])
    launch=CLI.proposal(args,inspect_environment=False)
    assert launch['single_training_allocation'] and launch['allocation_limit_hours']==480
    assert launch['max_train_hours']==480
    rec=recommend();assert rec['segments']==1 and rec['continuation_attempt_boundaries']==[0,1000000]
    assert rec['margin']==1.30 and rec['train_allocations_minutes'][0]*60>=rec['train_seconds']+900
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    launch=P.hashed(launch);calls=[]
    monkeypatch.setattr(S,'command',lambda argv,**kw:calls.append(argv) or str(900+len(calls)))
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:{'fixture':'fake_Slurm_controller_only'})
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    args.output.mkdir(parents=True)
    result=S.dispatch(args.output)
    assert set(result['jobs'])=={'train','complete','evaluate','report'}
    assert [r[-1] for r in calls]==['train','complete','evaluate','report']
    assert '--time='+str(rec['train_allocations_minutes'][0]) in calls[0]
    assert S.dispatch(args.output)['status']=='already_submitted' and len(calls)==4


def test_insufficient_single_ceiling_fails_instead_of_splitting():
    with pytest.raises(ValueError,match='no segmented fallback'):recommend(cap=120)
    assert recommend(single=False,cap=120)['segments']>1


@pytest.mark.parametrize('choice',[None,0,1,'yes'])
def test_invalid_single_mode_is_not_truthy_authority(choice):
    with pytest.raises(ValueError,match='must be boolean'):recommend(single=choice)


@pytest.mark.parametrize('mode',['status','review','resume','dispatch','repair','reconcile'])
def test_recovery_cannot_change_frozen_single_allocation_choice(mode):
    with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--reviewed','--single-training-allocation','--output','x'])


@pytest.mark.parametrize('fault',['segments','boundaries','missing_minutes','wrong_phase'])
def test_request_rejects_segmented_or_incomplete_plan_in_single_mode(tmp_path,fault):
    rec=deepcopy(recommend());phase='train'
    if fault=='segments':rec['segments']=2
    elif fault=='boundaries':rec['continuation_attempt_boundaries']=[0,500000,1000000]
    elif fault=='missing_minutes':rec.pop('train_allocations_minutes')
    else:phase='train_000'
    plan=P.hashed(dict(authorizes_training=True,tasks=[TASK],recommendation=rec))
    with pytest.raises(ValueError,match='forbids segmented or incomplete'):
        S.request(tmp_path,dict(single_training_allocation=True,account='fixture',allocation_limit_hours=480),phase,plan=plan)


def test_launch_authenticates_boolean_without_rewriting_legacy_mode(tmp_path):
    output=tmp_path/'checkpoints/part_ev_particle_field_sporc/test';(output/'source').mkdir(parents=True)
    (output/'source/probe.py').write_text('# source fixture\n')
    P.write(output/'source_manifest.json',P.inventory(output/'source'))
    row=dict(schema=SCHEMA,science_sha256=science_hash(),output=str(output),repo=str(tmp_path),
        platform='sporc',resources=PLATFORM,policy=POLICY,tasks=[TASK],source_sha256=P.verify_snapshot(output),
        storage_policy='owned_remaining_plus_reserve_v1',auto_production=True,max_train_hours=480,max_evaluate_hours=24)
    for extra in ({},{'single_training_allocation':False},{'single_training_allocation':True}):
        P.write(output/'launch.json',P.hashed(dict(row,**extra)));P.load_launch(output)
    P.write(output/'launch.json',P.hashed(dict(row,single_training_allocation=1)))
    with pytest.raises(ValueError,match='single-training-allocation'):P.load_launch(output)
