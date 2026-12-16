"""Real CPU scaler/Ranger proofs; no synthetic allocated-GPU evidence."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
import pytest
import torch
from part_ev_scalar_vector import overflow_probe as O,runtime as R,restart_packets as P,verification as V

torch.set_num_threads(2)


def make(root,*,prefix=1,emulate=False,exhaust=False):
    with pytest.MonkeyPatch.context() as patch:
        step=R.step
        if emulate:
            @contextmanager
            def precision(model,device,*,training):
                with torch.autocast('cpu',dtype=torch.float16,enabled=training):yield
            patch.setattr(R,'model_precision',precision)
        def update(*args,**kw):
            # Actual Inf injection is test-only: exercise an initial native
            # scaler skip deterministically, without a synthetic step result.
            kw['inject_overflow']=kw.get('inject_overflow',False) or exhaust or args[5]<prefix
            if emulate:kw['amp']=True
            return step(*args,**kw)
        patch.setattr(R,'step',update)
        row=V.overflow(torch.device('cpu'),root)
    return root,O.local_binding(),row


@pytest.fixture(scope='module')
def proof(tmp_path_factory):return make(tmp_path_factory.mktemp('populated_overflow'))


def transcript(case):
    root,identity,row=case
    return json.loads((root/row['packet']['file']).read_text())


def reseal(case,tmp_path,edit):
    root,identity,row=case;trace=transcript(case)
    (tmp_path/'states').mkdir()
    for path in (root/'states').glob('*.npz'):os.link(path,tmp_path/'states'/path.name)
    store=P.Store(tmp_path,identity);edit(trace,store)
    path=tmp_path/'rank_0.json';path.write_text(json.dumps(trace,allow_nan=False))
    return tmp_path,identity,O.summary(trace,store.descriptor(path))


def test_initial_real_skip_then_populated_injection_has_complete_independent_proof(proof):
    root,identity,row=proof
    assert row['attempt']==3 and row['settling_attempts']==2 and row['settling_skips']==1
    assert row['initial_scale']==32768. and row['final_scale']==16384. and row['lookahead']==1
    assert row['successful_updates_before']==1 and row['execution']=='cpu_real_scaler'
    assert O.validate(row,root,identity)
    trace=transcript(proof);store=P.Store(root,identity)
    initial=store.snapshot(trace['initial']);populated=store.snapshot(trace['settling'][-1]['snapshot'])
    assert not initial['optimizer']['inner']['state']
    assert len(populated['optimizer']['inner']['state'])==277
    assert trace['settling'][-1]['snapshot']['numeric']==trace['injected']['snapshot']['numeric']
    assert len(list((root/'states').glob('*.npz')))==2
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<128*2**20
    with pytest.raises(ValueError,match='Actual single-GH200'):O.validate(row,root,identity,actual=True)


def test_no_initial_skip_keeps_two_attempt_case(tmp_path):
    root,identity,row=make(tmp_path,prefix=0)
    assert row['attempt']==2 and row['settling_skips']==0 and row['initial_scale']==65536.
    assert O.validate(row,root,identity)


def test_actual_cpu_fp16_emulation_uses_same_bounded_native_scaler(tmp_path):
    root,identity,row=make(tmp_path,prefix=0,emulate=True)
    assert row['lookahead']==1 and 2<=row['attempt']<=65
    assert O.validate(row,root,identity)


@pytest.mark.parametrize('fault',['initial_scale','growth','attempt','lookahead','lr','input','short','profile','binding','injected_success'])
def test_resealed_transcript_cannot_change_native_progression_or_authority(proof,tmp_path,fault):
    def edit(trace,store):
        if fault=='initial_scale':trace['initial_scaler']['scale']=32768.
        elif fault=='growth':trace['injected']['growth_tracker']=1
        elif fault=='attempt':trace['injected']['attempt']=2
        elif fault=='lookahead':trace['injected']['lookahead']=0
        elif fault=='lr':trace['settling'][0]['learning_rate']=.0001
        elif fault=='input':trace['input_sha256']='a'*64
        elif fault=='short':trace['settling'].pop()
        elif fault=='profile':trace['profile']=dict(trace['profile'],max_settling_attempts=65)
        elif fault=='binding':trace['binding']=dict(trace['binding'],source_sha256='changed')
        else:trace['injected']['skipped']=0
    root,identity,row=reseal(proof,tmp_path,edit)
    with pytest.raises((ValueError,KeyError)):O.validate(row,root,identity)


@pytest.mark.parametrize('bank',['model','moment','slow','empty_moments'])
def test_even_tiny_resealed_state_changes_on_skip_are_rejected(proof,tmp_path,bank):
    def edit(trace,store):
        point=trace['injected']['snapshot'];value=deepcopy(store.read(point['numeric']))
        if bank=='model':next(iter(value['model'].values())).flatten()[0]+=1e-7
        elif bank=='moment':value['optimizer']['inner']['state'][0]['exp_avg'].flatten()[0]+=1e-7
        elif bank=='slow':value['optimizer']['slow'][0].flatten()[0]+=1e-7
        else:value['optimizer']['inner']['state']={}
        point['numeric']=store.write(value)
    root,identity,row=reseal(proof,tmp_path,edit)
    with pytest.raises(ValueError):O.validate(row,root,identity)


def test_missing_numerical_bank_and_legacy_green_record_cannot_admit(proof,tmp_path):
    with pytest.raises(ValueError,match='legacy record'):
        O.validate(dict(passed=True,attempt=2,lookahead=0,skipped=1,initial_scale=32768.,final_scale=16384.),None,O.local_binding())
    root,identity,row=reseal(proof,tmp_path,lambda t,s:None)
    (root/transcript(proof)['injected']['snapshot']['numeric']['file']).unlink()
    with pytest.raises((OSError,ValueError)):O.validate(row,root,identity)


def test_all_skip_prefix_exhausts_at_64_and_retains_failure_evidence(tmp_path):
    with pytest.raises(ValueError,match='one success within 64'):make(tmp_path,exhaust=True)
    trace=json.loads((tmp_path/'rank_0.json').read_text())
    assert not trace['complete'] and len(trace['settling'])==64 and trace['injected'] is None
    assert all(r['skipped']==1 and r['lookahead']==0 for r in trace['settling'])
    assert len(list((tmp_path/'states').glob('*.npz')))==1


def test_actual_authority_binding_rejects_other_worlds_without_claiming_gpu_execution():
    from part_ev_scalar_vector import config as C
    spec=dict(amp_gradient_policy=C.AMP_GRADIENT_POLICY,resources=C.PLATFORM,content_hash='a'*64,
        source_sha256='b'*64,science_sha256=C.science_hash(),environment={},initial_parameter_sha256={'candidate':'c'*64})
    row=O.binding(spec,'123',{'name':'binding_fixture_not_live_hardware'})
    assert row['profile']==O.VERSION and row['source_sha256']=='b'*64 and row['benchmark_job_id']=='123'
    spec['resources']=dict(C.PLATFORM,gpus=2)
    with pytest.raises(ValueError,match='Single-GH200'):O.binding(spec,'123',{})


def test_controller_calls_raw_overflow_gate_before_later_checks(proof,tmp_path,monkeypatch):
    from part_ev_scalar_vector import evidence as E
    from tests.test_part_ev_scalar_vector_saved_health_admission import branch_fixture
    # Use that fixture's real CPU observations, with explicitly isolated earlier
    # hardware gates. Stop immediately after the real local overflow validator.
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    values,labels=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    observed=R.step(model,opt,scaler,values,labels,0,amp=False,audit=True)['diagnostics']
    from part_ev_scalar_vector.model import inventory
    checks,spec=branch_fixture(monkeypatch,(observed,inventory(model)))
    def witness(rtol,atol):return dict(actual=0.,reference=0.,maximum_error=0.,maximum_tolerance_ratio=0.,rtol=rtol,atol=atol,elements=1)
    checks['execution']=dict(passed=True,checkpoint_rng_exact=True,two_graphs=True,native_trimmer_exact=True,
        execution='gh200',trimmer_calls=8,recompute_exception_cleanup=True,values=[witness(.002,.002)],
        gradients={p['name']:witness(.01,.001) for p in inventory(model)},
        chunk_gradients={str(i):witness(1e-7,1e-9) for i in range(57)},chunking=witness(1e-8,1e-10),cleanup=witness(.002,.002))
    class AfterOverflow(Exception):pass
    class Stop(dict):
        def __getitem__(self,k):raise AfterOverflow()
    checks['failure_detection']=Stop(passed=True)
    checks['overflow']=proof[2];calls=[];real_validate=O.validate
    monkeypatch.setattr(O,'binding',lambda *a:proof[1])
    def local(row,root,identity,**kw):
        assert kw['actual'] is True and root==tmp_path/'probes/overflow'
        calls.append(True);return real_validate(row,proof[0],identity)
    monkeypatch.setattr(O,'validate',local)
    with pytest.raises(AfterOverflow):E.validate_checks(checks,spec,packet_root=tmp_path,gpu={'cuda_rng_state_bytes':1})
    assert calls==[True]
