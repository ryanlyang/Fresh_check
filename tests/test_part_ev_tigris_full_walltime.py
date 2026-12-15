"""Operational allocation policy only; no hardware/runtime or science claims."""
from copy import deepcopy
from importlib import import_module
import pytest
from tests.test_part_ev_scalar_vector_continuation import measured

MODELS=('scalar_vector','particle_field','relational_template','latent_forest')


@pytest.fixture(params=MODELS)
def modules(request):
    package='part_ev_'+request.param
    return (request.param,import_module('scripts.submit_'+package),import_module(package+'.config'),
        import_module(package+'.continuation'),import_module(package+'.submission'),import_module(package+'.protocol'))


def test_new_default_covers_full_schedule_and_does_not_inherit_five_days(modules,tmp_path,monkeypatch):
    name,CLI,cfg,C,S,P=modules;monkeypatch.setattr(CLI,'ROOT',tmp_path)
    output=tmp_path/'checkpoints'/('part_ev_'+name)/'fullwalltime'
    args=CLI.parse(['--mode','pipeline','--reviewed','--output',str(output)])
    launch=CLI.proposal(args,inspect_environment=False)
    assert launch['single_training_allocation'] is True and launch['allocation_limit_hours'] is None
    assert launch['max_train_hours']==480 and launch['max_evaluate_hours']==24
    rec=C.recommend(*measured(1.15),dict(launch,allocation_limit_hours=480),audit_seconds=3.)
    assert rec['segments']==1 and rec['continuation_attempt_boundaries']==[0,1000000]
    assert rec['margin']==1.3 and rec['train_allocations_minutes'][0]>120*60
    assert rec['train_allocations_minutes'][0]*60>=rec['train_seconds']+900
    plan=P.hashed(dict(authorizes_training=True,tasks=[cfg.TASK],recommendation=rec))
    assert C.production_order(plan)==['train','complete','evaluate','report']
    argv=S.request(output,dict(launch,allocation_limit_hours=480),'train',plan=plan)
    assert '--time='+str(rec['train_allocations_minutes'][0]) in argv and '--gres=gpu:gh200:1' in argv
    assert '--signal=B:TERM@900' in argv and '--no-requeue' in argv
    assert S.enter_segment(output,plan,'train')==1000000


def test_over_limit_full_run_fails_without_splitting_and_explicit_opt_in_is_frozen(modules,tmp_path,monkeypatch):
    name,CLI,cfg,C,S,P=modules;monkeypatch.setattr(CLI,'ROOT',tmp_path)
    launch=dict(single_training_allocation=True,max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=120)
    with pytest.raises(ValueError,match='one.*allocation'):C.recommend(*measured(1.15),launch,audit_seconds=3.)
    bounded=C.recommend(*measured(1.15),dict(launch,single_training_allocation=False),audit_seconds=3.)
    assert bounded['segments']>1 and bounded['continuation_attempt_boundaries'][-1]==1000000
    assert sum(b//20000-a//20000 for a,b in zip(bounded['continuation_attempt_boundaries'],bounded['continuation_attempt_boundaries'][1:]))==50
    args=CLI.parse(['--mode','pipeline','--reviewed','--allow-bounded-continuation',
        '--output',str(tmp_path/'checkpoints'/('part_ev_'+name)/'explicit')])
    assert CLI.proposal(args,inspect_environment=False)['single_training_allocation'] is False
    for mode in ('review','status','dispatch','resume','reconcile','repair'):
        with pytest.raises(SystemExit):CLI.parse(['--mode',mode,'--reviewed','--output','x','--allow-bounded-continuation'])


@pytest.mark.parametrize('fault',['segments','boundary','missing_minutes','multiple_minutes','phase'])
def test_single_allocation_dispatch_refuses_short_or_segmented_authority(modules,fault,tmp_path):
    _,_,cfg,C,S,P=modules
    rec=C.recommend(*measured(),dict(single_training_allocation=True,max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=480),audit_seconds=3.)
    phase='train'
    if fault=='segments':rec['segments']=2
    if fault=='boundary':rec['continuation_attempt_boundaries']=[0,250000]
    if fault=='missing_minutes':rec.pop('train_allocations_minutes')
    if fault=='multiple_minutes':rec['train_allocations_minutes']*=2
    if fault=='phase':phase='train_000'
    with pytest.raises(ValueError):S.request(tmp_path,dict(account='fixture',single_training_allocation=True),phase,
        plan=dict(authorizes_training=True,tasks=[cfg.TASK],recommendation=rec))


def test_live_cap_and_cost_ceiling_are_separate_and_never_clamp_measured_work(modules,monkeypatch):
    _,_,_,C,S,_=modules
    monkeypatch.setattr(S,'command',lambda *a,**kw:'PartitionName=tigris State=UP MaxTime=7-00:00:00')
    assert S.allocation_limit(dict(allocation_limit_hours=None,max_train_hours=480))==168
    monkeypatch.setattr(S,'command',lambda *a,**kw:'PartitionName=tigris State=UP MaxTime=UNLIMITED')
    assert S.allocation_limit(dict(allocation_limit_hours=None,max_train_hours=480))==480
    assert S.allocation_limit(dict(allocation_limit_hours=120,max_train_hours=480))==120
    with pytest.raises(ValueError):C.recommend(*measured(1.15),dict(single_training_allocation=True,
        max_train_hours=120,max_evaluate_hours=24,allocation_limit_hours=480),audit_seconds=3.)


def test_legacy_launches_keep_their_frozen_policy_and_boolean_fields_are_validated(modules,tmp_path):
    name,_,cfg,C,S,P=modules
    output=tmp_path/'checkpoints'/('part_ev_'+name)/'legacy';source=output/'source';source.mkdir(parents=True)
    (source/'fixture.py').write_text('# Synthetic launch, no job or data.\n')
    P.write(output/'source_manifest.json',P.inventory(source))
    row=dict(schema=cfg.SCHEMA,science_sha256=cfg.science_hash(),output=str(output),repo=str(tmp_path),
        platform='tigris',resources=cfg.PLATFORM,policy=cfg.POLICY,tasks=[cfg.TASK],source_sha256=P.verify_snapshot(output),
        storage_policy='owned_remaining_plus_reserve_v1',auto_production=True,max_train_hours=480,max_evaluate_hours=24)
    if name!='latent_forest':
        P.write(output/'launch.json',P.hashed(row));assert 'single_training_allocation' not in P.load_launch(output)
        args=measured(1.15);limits=dict(max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=120)
        assert C.recommend(*args,limits,audit_seconds=3.)==C.recommend(*args,dict(limits,single_training_allocation=False),audit_seconds=3.)
    for choice in (False,True):
        P.write(output/'launch.json',P.hashed(dict(row,single_training_allocation=choice)))
        assert P.load_launch(output)['single_training_allocation'] is choice
    for choice in (1,0,None,'yes'):
        P.write(output/'launch.json',P.hashed(dict(row,single_training_allocation=choice)))
        with pytest.raises(ValueError):P.load_launch(output)


def test_summary_and_dispatch_reconstruct_full_cost_only_after_raw_gates(modules,monkeypatch,tmp_path):
    _,_,cfg,C,S,P=modules;E=import_module('part_ev_'+modules[0]+'.evidence')
    timing,val,io,cold,replay,metric,finite=measured(1.15);io['load_seconds']=.5
    m=dict(timing,validation=val,io=io,cold_start_seconds=cold,replay_timing=replay,finite_file=finite)
    calls=[]
    monkeypatch.setattr(E,'validate',lambda *a,**kw:calls.append('raw_validated') or m)
    raw=dict(complete=True,checks={'metrics':{'seconds':metric}},admission_audit=dict(seconds=3.,
        operations=['prepared_source_environment','raw_evidence_reconstruction','live_owned_accounting_reads']))
    launch=dict(content_hash='a'*64,account='fixture',python='/existing/python',output=str(tmp_path),auto_production=True,
        single_training_allocation=True,max_train_hours=480,max_evaluate_hours=24,allocation_limit_hours=480)
    summary=E.summarize(raw,{},launch);assert summary['passed'] and calls==['raw_validated']
    plan=P.hashed(dict(authorizes_training=True,tasks=[cfg.TASK],recommendation=summary['recommendation']))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'preflight',lambda *a:None)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:None)
    requests=[]
    def submit(argv,**kw):requests.append(argv);return str(100+len(requests))
    monkeypatch.setattr(S,'command',submit)
    S.finish_pipeline(tmp_path,launch);assert [r[-1] for r in requests]==['prepare','benchmark','summary','dispatch']
    S.dispatch(tmp_path);assert [r[-1] for r in requests[4:]]==['train','complete','evaluate','report']
    assert '--time='+str(summary['recommendation']['train_allocations_minutes'][0]) in requests[4]
    S.dispatch(tmp_path);assert len(requests)==8
    def failed(*a,**kw):raise ValueError('Required benchmark gate failed')
    monkeypatch.setattr(E,'validate',failed)
    bad=E.summarize(raw,{},launch);assert not bad['passed'] and not bad['authorizes_training'] and bad['recommendation'] is None


def test_sporc_shared_defaults_remain_unchanged_by_tigris_policy():
    for name in ('scalar_vector','particle_field','relational_template'):
        assert import_module('part_ev_'+name+'_sporc.config').DEFAULT_ALLOCATION_HOURS==120
        assert import_module('part_ev_'+name+'.config').DEFAULT_ALLOCATION_HOURS is None
