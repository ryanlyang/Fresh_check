"""Guarded execution lifecycle and measured maintenance windows; CPU/fake Slurm only."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from part_ev_relational_compiled_sporc import continuation as K,submission as S,protocol as P
from part_ev_relational_compiled_sporc import execution as X,evidence as E,config as C,recovery as R
from scripts import submit_part_ev_relational_compiled_sporc as CLI
from tests.test_part_ev_relational_compiled_sporc_continuation import measured
from tests.test_part_ev_relational_compiled_sporc_recovery import state


def authority(root,*,tau=2.,first=180):
    launch=P.hashed(dict(account='fixture-account',output=str(root),python=sys.executable,
        allocation_limit_hours=480,max_train_hours=960,max_evaluate_hours=24,
        first_allocation_hours=first,pause_after_first_allocation=True,
        auto_production=True,single_training_allocation=False,source_sha256='b'*64))
    args=measured(tau);rec=K.recommend(*args,launch,audit_seconds=3.)
    plan=P.hashed(dict(authorizes_training=True,tasks=[C.TASK],source_sha256='b'*64,
        recommendation=rec,runtime={'gpu':{'cuda_rng_state_bytes':16}}))
    benchmark=P.hashed(dict(models={'candidate':dict(validation=args[1],io=args[2],replay_timing=args[4])}))
    for name,row in (('launch',launch),('production',plan),('benchmark',benchmark)):P.write(root/(name+'.json'),row)
    return launch,plan,benchmark


def dispatch_fixture(root,monkeypatch):
    launch,plan,_=authority(root);calls=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:calls.append('authenticate'))
    monkeypatch.setattr(S,'preflight',lambda *a:calls.append('preflight'))
    monkeypatch.setattr(S,'command',lambda argv,**kw:calls.append(argv) or str(100+len(calls)))
    return launch,plan,calls


def test_full_measured_schedule_first_180_later_480_and_same_scientific_budget(tmp_path):
    launch,plan,_=authority(tmp_path);rec=plan['recommendation'];b=rec['continuation_attempt_boundaries']
    assert rec['train_allocations_minutes'][0]==180*60 and launch['allocation_limit_hours']==480
    assert all(0<m<=480*60 for m in rec['train_allocations_minutes'][1:])
    assert b[0]==0 and b[-1]==1000000 and b[1]%20000==0 and 0<b[1]<1000000
    assert sum(t-s for s,t in zip(b,b[1:]))==1000000
    assert sum(t//20000-s//20000 for s,t in zip(b,b[1:]))==50
    assert rec['manual_pause_allowance_seconds']>0
    assert sum(rec['train_allocations_minutes'])<rec['projected_reserved_training_minutes']<=960*60
    assert rec['train_hours']<=960 and rec['train_seconds']<=960*3600
    assert K.dispatch_order(plan,launch)==['train_000']
    assert K.production_order(plan)[-3:]==['complete','evaluate','report']


def test_first_job_admission_rejects_infeasibility_instead_of_shortening_science(tmp_path):
    with pytest.raises(ValueError,match='infeasible'):authority(tmp_path/'slow',tau=3.)
    with pytest.raises(ValueError,match='infeasible'):authority(tmp_path/'tiny_first',tau=2.,first=1)
    launch,plan,_=authority(tmp_path/'fast',tau=.1)
    assert plan['recommendation']['segments']==1 and K.dispatch_order(plan,launch)==['train']
    assert plan['recommendation']['train_allocations_minutes']==[10800]


@pytest.mark.parametrize('field,value',[('first_allocation_hours',481),('first_allocation_hours',True),
    ('first_allocation_hours',0),('pause_after_first_allocation',False),('max_train_hours',120)])
def test_invalid_initial_authority_rejects(field,value):
    launch=dict(first_allocation_hours=180,pause_after_first_allocation=True,allocation_limit_hours=480)
    launch[field]=value
    with pytest.raises(ValueError):K.initial_limit(launch)


def test_dispatch_queues_exactly_one_180_hour_job_and_never_the_deferred_tail(tmp_path,monkeypatch):
    launch,plan,calls=dispatch_fixture(tmp_path,monkeypatch)
    result=S.dispatch(tmp_path);requests=[c for c in calls if isinstance(c,list)]
    assert list(result['jobs'])==['train_000'] and len(requests)==1
    assert '--time=10800' in requests[0] and '--gres=gpu:a100:2' in requests[0]
    assert requests[0][-1]=='train_000' and result['pause_after_first_allocation'] is True
    assert result['deferred_phases']==K.production_order(plan)[1:]
    assert S.dispatch(tmp_path)['status']=='already_submitted'
    assert S.dispatch(tmp_path,reviewed=True)['status']=='already_submitted'
    assert len([c for c in calls if isinstance(c,list)])==1
    with pytest.raises(ValueError,match='Deferred maintenance tail'):
        S.submit_one(tmp_path,launch,'train_001',prefix='production',plan=plan)
    assert len(S.journal(tmp_path,'production'))==1


def test_missing_benchmark_reconstruction_never_reaches_initial_production(tmp_path,monkeypatch):
    _,_,calls=dispatch_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(P,'production_spec',lambda *a:(_ for _ in ()).throw(ValueError('Missing full benchmark')))
    with pytest.raises(ValueError,match='Missing full benchmark'):S.dispatch(tmp_path)
    assert not any(isinstance(c,list) for c in calls)
    assert not (tmp_path/'production_submissions.json').exists()


def test_changing_first_request_cannot_reuse_admitted_plan(tmp_path):
    launch,plan,_=authority(tmp_path);bad=deepcopy(launch);bad['first_allocation_hours']=240
    with pytest.raises(ValueError,match='reconstructed admission'):K.dispatch_order(plan,bad)


def test_after_first_job_recovery_can_request_twenty_days_and_retains_counters(tmp_path,monkeypatch):
    from part_ev_relational_compiled_sporc import engine,runtime,restart
    from part_ev_relational_compiled_sporc.retention import CheckpointStore
    launch,plan,calls=dispatch_fixture(tmp_path,monkeypatch);S.dispatch(tmp_path)
    prefix=plan['recommendation']['continuation_attempt_boundaries'][1]
    saved=dict(state=state(prefix,prefix//20000))
    monkeypatch.setattr(P,'load_production',lambda *a,**kw:plan)
    monkeypatch.setattr(CheckpointStore,'load',lambda *a:saved)
    monkeypatch.setattr(runtime,'fresh',lambda *a:(object(),object(),object()))
    restored=[]
    monkeypatch.setattr(restart,'restore',lambda *a,**kw:restored.append(deepcopy(a[0]['state'])))
    monkeypatch.setattr(engine,'verify_history',lambda *a,**kw:[])
    monkeypatch.setattr(engine,'authority',lambda *a:{})
    monkeypatch.setattr(S,'job_states',lambda jobs:{j:'FAILED' for j in jobs})
    monkeypatch.setattr(R,'training_accounting',lambda *a:dict(jobs=[],elapsed_seconds=180*3600))
    before=deepcopy(saved)
    result=S.resume(tmp_path,allocation_hours=480)
    receipt=P.checked(tmp_path/result['recovery_allocation'])
    assert receipt['allocation_limit_hours']==480 and receipt['state']==saved['state']==restored[0]
    assert saved==before and receipt['production_sha256']==plan['content_hash']
    assert list(result['jobs'])==K.production_order(plan)
    assert receipt['phases']['train_000']['minutes']<180*60
    assert any(180*60<r['minutes']<=480*60 for r in receipt['phases'].values())
    assert receipt['accounting']['elapsed_seconds']+sum(r['minutes'] for r in receipt['phases'].values())*60<=960*3600
    assert S.journal(tmp_path,'resume_001')


def test_recovery_after_first_job_still_enforces_remaining_total_budget(tmp_path):
    launch,plan,_=authority(tmp_path);prefix=plan['recommendation']['continuation_attempt_boundaries'][1]
    with pytest.raises(ValueError,match='total training budget'):
        receipt=R.receipt(tmp_path,launch,plan,state(prefix,prefix//20000),
            dict(jobs=[],elapsed_seconds=959*3600),'resume_001',480)
        P.write(tmp_path/'resume_001_allocation.json',receipt)
        R.validate_receipt(tmp_path,launch,plan,'resume_001')


def test_cli_keeps_first_ceiling_separate_and_resume_uses_frozen_maximum():
    root=CLI.ROOT/'checkpoints/part_ev_relational_compiled_sporc/_maintenance_local_plan_fixture'
    args=CLI.parse(['--mode','pipeline','--reviewed','--platform','sporc','--output',str(root),
        '--allocation-hours','480','--first-allocation-hours','180','--max-train-hours','960'])
    proposal=CLI.proposal(args,inspect_environment=False)
    assert proposal['first_allocation_hours']==180 and proposal['allocation_limit_hours']==480
    assert proposal['pause_after_first_allocation'] is True and proposal['max_train_hours']==960
    for bad in ('0','481'):
        with pytest.raises(SystemExit):CLI.parse(['--mode','plan','--output',str(root),'--first-allocation-hours',bad])
    with pytest.raises(SystemExit):CLI.parse(['--mode','resume','--reviewed','--output',str(root),'--first-allocation-hours','180'])


def test_live_partition_cannot_silently_shorten_the_reviewed_later_ceiling(monkeypatch):
    root=CLI.ROOT/'checkpoints/part_ev_relational_compiled_sporc/_maintenance_local_plan_fixture'
    args=CLI.parse(['--mode','pipeline','--reviewed','--platform','sporc','--output',str(root),
        '--allocation-hours','480','--first-allocation-hours','180','--max-train-hours','960'])
    intended=CLI.proposal(args,inspect_environment=False);intended['environment']={'fixture':'CPU preflight only'}
    monkeypatch.setattr(CLI,'proposal',lambda *a:intended)
    monkeypatch.setattr(S,'command',lambda *a,**kw:'a'*40)
    monkeypatch.setattr(S,'dirty_relevant',lambda *a:[])
    monkeypatch.setattr(S.shutil,'disk_usage',lambda *a:SimpleNamespace(free=2**50))
    monkeypatch.setattr(S,'allocation_limit',lambda *a:240)
    monkeypatch.setattr(S,'freeze',lambda *a:pytest.fail('Shortened future ceiling reached source freezing'))
    with pytest.raises(ValueError,match='reviewed later-allocation ceiling'):CLI.launch(args)
    assert not root.exists()


def guard_fixture():
    reference=dict(policy=X.H.CORE_POLICY,path='labelled installed source fixture',
        original_function_ast_sha256='a'*64,fixed_function_ast_sha256='b'*64)
    proof=dict(reference,active=True,cpu_test=False,restored=False,installed_source_unchanged=True,
        original_code_sha256='c'*64,fixed_code_sha256='d'*64)
    return reference,proof


@pytest.mark.parametrize('fault',['missing','cpu','inactive','changed_source','restored','changed_ast','policy','code'])
def test_guard_admission_rejects_missing_changed_or_nonactual_execution(fault):
    reference,proof=guard_fixture();spec=dict(environment=dict(partitioner_guard=reference))
    E.partitioner_guard(proof,spec)  # Labelled metadata/controller fixture only.
    proof=deepcopy(proof)
    if fault=='missing':proof=None
    if fault=='cpu':proof['cpu_test']=True
    if fault=='inactive':proof['active']=False
    if fault=='changed_source':proof['installed_source_unchanged']=False
    if fault=='restored':proof['restored']=True
    if fault=='changed_ast':proof['fixed_function_ast_sha256']='e'*64
    if fault=='policy':proof['policy']['version']='unreviewed'
    if fault=='code':proof['fixed_code_sha256']=proof['original_code_sha256']
    with pytest.raises(ValueError):E.partitioner_guard(proof,spec)


@pytest.mark.parametrize('failure',[False,True])
def test_actual_session_path_scopes_guard_without_writing_an_environment(tmp_path,monkeypatch,failure):
    from part_ev_relational_template import matching
    from scripts import part_ev_relational_solver_execution as native
    original=matching._outer;path=tmp_path/'installed_fixture.py';path.write_bytes(b'CPU scope fixture')
    _,proof=guard_fixture();proof['path']=str(path);proof.pop('active');proof.pop('cpu_test')
    seen=[]
    @contextmanager
    def overlay():
        seen.append('enter')
        try:yield proof
        finally:proof['restored']=True;seen.append('exit')
    monkeypatch.setattr(X.H,'overlay',overlay)
    monkeypatch.setitem(X.H.CORE_POLICY,'installed_source_sha256',X.H.sha(path.read_bytes()))
    # Do not compile a GPU backend on CPU: only test the genuine Session lifetime
    # path. Its tensor/restart computations have separate real CPU/AOT tests.
    real_execution=native.Execution
    monkeypatch.setattr(native,'Execution',lambda **kw:real_execution(backend='eager',cpu_test=True))
    try:
        with X.Session(tmp_path) as session:
            assert seen==['enter'] and session.evidence()['partitioner']['active']
            if failure:raise RuntimeError('labelled execution failure')
    except RuntimeError:
        assert failure
    assert seen==['enter','exit'] and proof['restored'] and path.read_bytes()==b'CPU scope fixture'
    assert matching._outer is original and X.CURRENT is None


def test_frozen_source_closure_includes_guard_and_maintenance_authority():
    for name in ('scripts/part_ev_relational_partitioner_fix.py',
                 'part_ev_relational_compiled_sporc/MAINTENANCE_CONTINUATION.md'):
        assert name in P.SOURCE_FILES and P.source_allowed(name)
    assert X.POLICY['partitioner']==X.H.CORE_POLICY
