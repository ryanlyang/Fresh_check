"""Synthetic authority fixtures; complete original validator body is retained."""
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace
import pytest
from part_ev_axial_half_sporc_allocation import admission,policy as K,source


@pytest.fixture
def setup(tmp_path,monkeypatch):
    c=import_module(K.PACKAGE+'.context').context();P=c.protocol;E=c.port('evidence');S=c.port('submission')
    output=tmp_path/'run';output.mkdir()
    launch=P.hashed(dict(output=str(output),source_sha256='a'*64,allocation_limit_hours=480,
        max_train_hours=None,max_evaluate_hours=None))
    spec=dict(content_hash='b'*64,source_sha256='a'*64,environment={'fixture':True},inventory={'fixture':True},
        data_contents_sha256='c'*64,data_config_sha256='d'*64,model_inventories={'fixture':True},
        initial_parameter_sha256={'candidate':'e'*64},recipes={'fixture':True},amp_gradient_fixtures={'fixture':True},
        input_quality_sha256='f'*64)
    timed=dict(rank=0,windows=[dict(seconds=260.,steps=100)],seconds=260.,measured_steps=100)
    candidate=dict(training=[deepcopy(timed),dict(timed,rank=1)],stress=[deepcopy(timed),dict(timed,rank=1)],
        validation=dict(seconds=100.,metric_seconds=1.),io=dict(restart_seconds=20.,weights_seconds=.5,weights_load_seconds=.2),
        replay_timing=dict(train_seconds_per_batch=.02,val_seconds_per_batch=.1),cold_start_seconds=300.,
        finite_file=dict(processing_seconds=20.,write_seconds=.2,read_seconds=.1))
    raw=P.hashed(dict(complete=True,admission_audit_seconds=550.,checks={'metrics':{'seconds':3.}},runtime={'gpu':{'fixture':True}}))
    P.write(output/'benchmark.json',raw);calls=[];owners=[]
    def validate(*args,**kwargs):calls.append((args,kwargs));return candidate
    monkeypatch.setattr(E,'validate',validate)
    old=E.summarize(raw,spec,launch,packet_root=output)
    assert old['complete'] and not old['passed'] and old['failures'][0].startswith('ValueError: Measured production requires')
    P.write(output/'summary.json',P.hashed(old))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'load',lambda *a,**kw:spec)
    monkeypatch.setattr(source,'verify',lambda *a:dict(content_hash='1'*64))
    def owner(*args):owners.append(args);return {'prepare_job':'111','benchmark_job':'112','fixture':True}
    monkeypatch.setattr(S,'authenticate_benchmark',owner)
    calls.clear()
    return SimpleNamespace(c=c,P=P,E=E,S=S,out=output,launch=launch,spec=spec,raw=raw,old=old,
        calls=calls,owners=owners,candidate=candidate,validate=validate)


def test_admission_changes_only_full_cost_single_job_gate_and_preserves_original_files(setup):
    f=setup;before={p.name:p.read_bytes() for p in f.out.iterdir()};original=deepcopy(f.launch)
    plan=admission.construct(f.out,f.c)
    assert len(f.calls)==len(f.owners)==1
    assert plan['authorizes_training'] and plan['authorization_scope']=='explicit_manual_bounded_allocations_only'
    assert plan['recommendation']['requested_train_seconds']>480*3600
    assert plan['recommendation']['margin']==1.3 and plan['historical_summary_passed'] is False
    assert plan['allocation_policy_sha256']==K.POLICY_SHA256
    assert plan['science_sha256']==f.c.C.science_hash() and plan['resources']==f.c.C.PLATFORM
    assert {p.name:p.read_bytes() for p in f.out.iterdir()}==before and f.launch==original
    assert f.calls[0][0][2] is f.launch  # The complete validator sees the real authority.


@pytest.mark.parametrize('failure',['independent_math','geometry','precision','memory','restart','storage','loader'])
def test_any_original_raw_gate_failure_blocks_new_admission(setup,monkeypatch,failure):
    f=setup
    def invalid(*a,**k):raise ValueError('original '+failure+' failed')
    monkeypatch.setattr(f.E,'validate',invalid)
    with pytest.raises(ValueError,match='Original raw admission failed'):admission.construct(f.out,f.c)
    assert not f.owners and not (f.out/'production.json').exists()


@pytest.mark.parametrize('change',['different_failure','incomplete','extra_failure','changed_minutes','green_summary'])
def test_historical_summary_cannot_be_reinterpreted_as_only_walltime_failure(setup,change):
    f=setup;row=deepcopy(f.old)
    if change=='different_failure':row['failures']=['ValueError: numerical mismatch']
    elif change=='incomplete':row['complete']=False
    elif change=='extra_failure':row['failures'].append('ValueError: memory')
    elif change=='changed_minutes':row['failures'][0]=row['failures'][0].replace('minutes','other minutes')
    else:row.update(passed=True,authorizes_training=True,failures=[])
    f.P.write(f.out/'summary.json',f.P.hashed(row))
    with pytest.raises(ValueError,match='Historical summary'):admission.construct(f.out,f.c)
    assert not f.owners


@pytest.mark.parametrize('ceiling',['max_train_hours','max_evaluate_hours'])
def test_explicit_original_aggregate_and_evaluation_ceilings_are_not_removed(setup,ceiling):
    f=setup;launch=dict(f.launch,**{ceiling:1})
    if ceiling=='max_evaluate_hours':
        f.candidate['finite_file']['processing_seconds']=7200.
    result=admission.full_summary(f.c,f.raw,f.spec,launch,f.out)
    assert not result['passed'] and result['failures']


def test_evaluation_still_must_fit_live_limit(setup):
    f=setup;f.candidate['finite_file']['processing_seconds']=480*3600
    result=admission.full_summary(f.c,f.raw,f.spec,f.launch,f.out)
    assert not result['passed'] and 'evaluation exceeds live' in result['failures'][0]


def test_owned_scheduler_identity_failure_blocks_admission(setup,monkeypatch):
    f=setup
    def invalid(*a):raise ValueError('foreign owned allocation')
    monkeypatch.setattr(f.S,'authenticate_benchmark',invalid)
    with pytest.raises(ValueError,match='foreign owned'):admission.construct(f.out,f.c)


def test_metadata_changes_during_review_are_rejected(setup,monkeypatch):
    f=setup
    def changed(*args):
        f.P.write(f.out/'benchmark.json',f.P.hashed(dict(fixture='changed after raw review')))
        return {'fixture':True}
    monkeypatch.setattr(f.S,'authenticate_benchmark',changed)
    with pytest.raises(ValueError,match='changed during independent admission'):admission.construct(f.out,f.c)
