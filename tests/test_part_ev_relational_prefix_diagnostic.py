"""Local stdlib/CPU and fake Slurm checks; no actual A100 diagnostic evidence."""
from copy import deepcopy
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]


def local(name):
    spec=importlib.util.spec_from_file_location('_test_'+name,ROOT/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


P=local('part_ev_relational_prefix_policy')
S=local('submit_part_ev_relational_prefix')


def fixture(tmp_path):
    root=tmp_path/'campaign';source=root/'source';source.mkdir(parents=True)
    (source/'fixture.py').write_text('# Synthetic archive metadata only\n')
    manifest={'fixture.py':P.sha(source/'fixture.py')};P.write(root/'source_manifest.json',manifest)
    P.write(root/'input_quality.json',{'fixture':'metadata only'})
    launch=P.hashed(dict(schema='part_ev_relational_compiled_sporc_v1',output=str(root),
        platform='sporc',resources=dict(machine='x86_64',gpu='a100',gpus=2),source_sha256=P.digest(manifest),
        science_sha256='c'*64,environment={'fixture':'CPU only'},account='fixture-account',python=sys.executable))
    P.write(root/'launch.json',launch)
    spec=P.hashed(dict(schema=launch['schema'],launch_sha256=launch['content_hash'],
        source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],
        environment=launch['environment'],input_quality_sha256=P.sha(root/'input_quality.json')))
    P.write(root/'campaign.json',spec)
    return root,P.authenticate(root)


def test_failed_benchmark_archive_authentication_does_not_require_or_create_benchmark(tmp_path):
    root,identity=fixture(tmp_path)
    before={p.relative_to(root).as_posix():P.sha(p) for p in root.rglob('*') if p.is_file()}
    assert P.authenticate(root)==identity and not (root/'benchmark.json').exists()
    assert before=={p.relative_to(root).as_posix():P.sha(p) for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('fault',['source_bytes','extra_source','manifest','launch','preparation','input_quality','gpu','schema'])
def test_changed_archive_or_wrong_platform_cannot_be_diagnosed_as_original(tmp_path,fault):
    root,_=fixture(tmp_path)
    if fault=='source_bytes':(root/'source/fixture.py').write_text('changed')
    if fault=='extra_source':(root/'source/untracked.py').write_text('extra')
    if fault=='manifest':P.write(root/'source_manifest.json',{})
    if fault in ('launch','gpu','schema'):
        r=P.checked(root/'launch.json');r.pop('content_hash')
        if fault=='launch':r['source_sha256']='f'*64
        if fault=='gpu':r['resources']['gpus']=4
        if fault=='schema':r['schema']='unrelated'
        P.write(root/'launch.json',P.hashed(r))
    if fault=='preparation':
        r=P.checked(root/'campaign.json');r.pop('content_hash');r['launch_sha256']='f'*64;P.write(root/'campaign.json',P.hashed(r))
    if fault=='input_quality':P.write(root/'input_quality.json',{'changed':True})
    with pytest.raises(ValueError):P.authenticate(root)


def test_freeze_closes_new_diagnostic_sources_and_preserves_failed_campaign(tmp_path):
    root,identity=fixture(tmp_path);output=tmp_path/'diagnostic'
    before=P.sha(root/'campaign.json');row=S.freeze(output,identity)
    assert P.validate_bundle(output,identity)==row
    assert P.sha(root/'campaign.json')==before and not (root/'benchmark.json').exists()
    assert set(row['sources_sha256'])==set(P.FILES)|{'worker.sh'}
    assert row['authorizes_training'] is row['production_submission'] is False
    assert len(row['request'])>10 and '--time=30' in row['request'] and '--gres=gpu:a100:2' in row['request']
    with pytest.raises(FileExistsError):S.freeze(output,identity)


@pytest.mark.parametrize('name',[*P.FILES,'worker.sh','request.json'])
def test_changed_diagnostic_bytes_never_reach_worker(tmp_path,name):
    root,identity=fixture(tmp_path);output=tmp_path/'diagnostic';S.freeze(output,identity)
    with (output/name).open('a') as stream:stream.write('\nchanged')
    with pytest.raises((ValueError,json.JSONDecodeError)):P.validate_bundle(output,identity)


def test_rank_local_stage_survives_exception_with_no_collective_and_no_rng_change(tmp_path):
    random.seed(112);state=random.getstate()
    with pytest.raises(RuntimeError,match='synthetic stall substitute'):
        with P.Trace(tmp_path,1,'local',dict(fixture=True),watchdog=False) as trace:
            with trace.stage('independent.math'):
                with trace.stage('math.algebra_case.97'):raise RuntimeError('synthetic stall substitute')
    row=P.checked(tmp_path/'rank_1_progress.json')
    assert row['authorizes_training'] is row['production_submission'] is False
    assert [(r['event'],r['stage']) for r in row['events']][-3:]==[
        ('failed','math.algebra_case.97'),('failed','independent.math'),('failed','worker')]
    assert row['events'][-2]['duration_seconds']>=0 and random.getstate()==state
    with pytest.raises(ValueError,match='Existing'):P.Trace(tmp_path,1,'local',{},watchdog=False).__enter__()


def test_faulthandler_is_armed_before_work_and_cancelled_on_failure(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(P.faulthandler,'dump_traceback_later',lambda *a,**k:calls.append(('arm',a,k)))
    monkeypatch.setattr(P.faulthandler,'cancel_dump_traceback_later',lambda:calls.append(('cancel',)))
    with pytest.raises(ValueError):
        with P.Trace(tmp_path,0,'123',{}):raise ValueError('fixture')
    assert calls[0][0]=='arm' and calls[0][1]==(60,) and calls[0][2]['repeat'] and not calls[0][2]['exit']
    assert calls[-1]==('cancel',) and (tmp_path/'rank_0_stacks.log').exists()


def test_real_subprocess_stack_watchdog_captures_blocked_python_call(tmp_path):
    # A 0.1-second synthetic interval tests the same native watchdog primitive.
    # This is a local Python sleep, not a CUDA hang or hardware proof.
    code='''import importlib.util,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('prefix',sys.argv[1]);P=importlib.util.module_from_spec(s);s.loader.exec_module(P)
P.DECLARATION['stack_interval_seconds']=.1
with P.Trace(Path(sys.argv[2]),0,'local',{}) as trace:
    with trace.stage('synthetic.blocked'):time.sleep(.3)
'''
    result=subprocess.run([sys.executable,'-B','-S','-c',code,str(ROOT/'scripts/part_ev_relational_prefix_policy.py'),str(tmp_path)],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr
    text=(tmp_path/'rank_0_stacks.log').read_text()
    assert 'Timeout' in text and '<string>' in text and 'Thread' in text
    assert P.checked(tmp_path/'rank_0_progress.json')['events'][-1]['event']=='end'


def test_original_independent_entrypoint_calls_are_preserved_and_wrappers_restore(tmp_path):
    import torch
    from part_ev_relational_template import math_verification as math
    torch.set_num_threads(2)
    original=math.algebra_case;expected=original(2,torch.device('cpu'))
    calls=[]
    def all_call(fn,world):calls.append(world);return fn()
    R=SimpleNamespace(all_call=all_call)
    def archived(device,rank,world,R,**kwargs):
        rows={}
        for key in P.CHECKS:
            rows[key]=R.all_call(lambda key=key:math.algebra_case(2,device) if key=='math' else {'fixture':key},world)
        return dict(rank=rank,checks=rows,fixture='CPU labelled scaffolding')
    V=SimpleNamespace(V=SimpleNamespace(math_checks=math.math_checks),independent=archived)
    rng=torch.get_rng_state().clone();python_rng=random.getstate()
    with P.Trace(tmp_path,0,'local',{},watchdog=False) as trace:
        result=P.independent(trace,V,R,torch.device('cpu'),0,2,output=tmp_path)
    assert result['checks']['math']==expected and calls==[2]*7
    assert R.all_call is all_call and math.algebra_case is original
    assert torch.equal(torch.get_rng_state(),rng) and random.getstate()==python_rng
    row=P.checked(tmp_path/'rank_0_progress.json')
    names=[v['stage'] for v in row['events'] if v['event']=='begin']
    assert 'math.algebra_case.2' in names
    assert [x for x in names if x.startswith('independent.')]==['independent.'+k for k in P.CHECKS]


def test_incomplete_or_failed_independent_call_restores_overlay(tmp_path):
    from part_ev_relational_template import math_verification as math
    original=math.algebra_case
    def failed(fn,world):raise RuntimeError('labelled collective failure')
    R=SimpleNamespace(all_call=failed)
    def archived(device,rank,world,R,**kw):return R.all_call(lambda:None,world)
    V=SimpleNamespace(V=SimpleNamespace(math_checks=math.math_checks),independent=archived)
    with pytest.raises(RuntimeError,match='collective'):
        with P.Trace(tmp_path,0,'local',{},watchdog=False) as trace:P.independent(trace,V,R,None,0,2)
    assert R.all_call is failed and math.algebra_case is original


@pytest.mark.parametrize('reply',[None,'not an acknowledgement','123'])
def test_single_diagnostic_submission_has_durable_unknown_intent_and_no_retry(tmp_path,monkeypatch,reply):
    root,identity=fixture(tmp_path);output=tmp_path/'diagnostic';S.freeze(output,identity);calls=[]
    def command(argv,**kwargs):
        calls.append(argv)
        if reply is None:raise subprocess.TimeoutExpired(argv,10)
        return reply
    monkeypatch.setattr(S.subprocess,'check_output',command)
    if reply=='123':assert S.submit(output,identity,{})['job_id']=='123'
    else:
        with pytest.raises((ValueError,subprocess.TimeoutExpired)):S.submit(output,identity,{})
        assert P.strict_json((output/'submission.json').read_text())['status']=='unknown'
    with pytest.raises(ValueError,match='intent already'):S.submit(output,identity,{})
    assert len(calls)==1 and '--time=30' in calls[0]
    assert calls[0][0]=='sbatch' and not any('dispatch' in str(v) for v in calls[0])


def test_stdout_metadata_cannot_authorize_production_and_storage_bound_is_checked(tmp_path):
    from part_ev_relational_compiled_sporc import evidence
    row=P.hashed(dict(schema=P.SCHEMA,diagnostic_prefix_complete=True,authorizes_training=False))
    assert evidence.summarize(row,{},{} )['passed'] is False
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(P.DECLARATION,'diagnostic_bytes',2)
        (tmp_path/'large').write_bytes(b'123')
        with pytest.raises(ValueError,match='storage bound'):P.space(tmp_path)


def test_help_is_stdlib_only_and_generated_worker_has_valid_syntax(tmp_path):
    root,identity=fixture(tmp_path);output=tmp_path/'diagnostic';S.freeze(output,identity)
    for name in ('submit_part_ev_relational_prefix.py','diagnose_part_ev_relational_prefix.py'):
        r=subprocess.run([sys.executable,'-B','-S',str(ROOT/'scripts'/name),'--help'],capture_output=True,text=True,timeout=20)
        assert r.returncode==0,r.stderr
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path('/bin/bash')
    if bash.exists():
        r=subprocess.run([str(bash),'-n',str(output/'worker.sh')],capture_output=True,text=True)
        assert r.returncode==0,r.stderr
    text=(output/'worker.sh').read_text()
    assert '--nproc_per_node=2' in text and '--max_restarts=0' in text and '--nnodes=1' in text
    assert '${!NCCL_@}' in text and 'sha256sum --quiet -c diagnostic.sha256' in text
    assert 'CUDA_VISIBLE_DEVICES=' not in text and 'conda' not in text and 'module load' not in text


def test_plan_is_read_only_and_never_requires_existing_benchmark_json(tmp_path,monkeypatch,capsys):
    root,identity=fixture(tmp_path);repo=tmp_path/'repo';repo.mkdir();output=repo/'diagnostics/prefix'
    monkeypatch.setattr(S,'ROOT',repo)
    assert S.main(['--mode','plan','--campaign',str(root),'--output',str(output)])==0
    assert not output.exists() and '"authorizes_training": false' in capsys.readouterr().out


@pytest.mark.parametrize('stage,fault',[('prefix',v) for v in (None,'load','prefix')]+[
    (s,v) for s in ('compiler','partitioner') for v in (None,'load','prefix','compiler','profile')]+[
    ('partitioner','guard')])
def test_worker_records_startup_and_local_failures_without_running_later_benchmark(tmp_path,monkeypatch,stage,fault):
    from part_ev_relational_compiled_sporc import context,protocol,execution,benchmark
    from part_ev_relational_template import diagnostics
    import time
    worker=local('diagnose_part_ev_relational_prefix')
    root,identity=fixture(tmp_path);output=tmp_path/'diagnostic';S.freeze(output,identity,stage)
    archive_before={p.relative_to(root).as_posix():P.sha(p) for p in root.rglob('*') if p.is_file()}
    seen=[]
    monkeypatch.setattr(worker,'policy',lambda:P)
    monkeypatch.setattr(P.faulthandler,'dump_traceback_later',lambda *a,**k:seen.append('watchdog'))
    monkeypatch.setattr(P.faulthandler,'cancel_dump_traceback_later',lambda:None)
    for key,value in dict(RANK='0',LOCAL_RANK='0',WORLD_SIZE='2',SLURM_JOB_ID='123',
        SLURM_CPUS_PER_TASK='8',SLURM_JOB_END_TIME=str(time.time()+1800)).items():monkeypatch.setenv(key,value)
    def load(*a,**kw):
        seen.append('archived_load')
        if fault=='load':raise ValueError('labelled metadata failure')
        return dict(content_hash=identity['authority']['campaign_sha256'])
    monkeypatch.setattr(protocol,'load',load)
    monkeypatch.setattr(protocol,'load_launch',lambda *a,**kw:identity['launch'])
    monkeypatch.setattr(execution,'configure',lambda *a:seen.append('configure'))
    class Session:
        def __init__(self,*a):pass
        def __enter__(self):seen.append('session');return self
        def __exit__(self,*a):pass
        @contextmanager
        def eager_reference(self):seen.append('exact_eager');yield
    monkeypatch.setattr(execution,'Session',Session)
    class Sampler:
        def start(self):seen.append('original_sampler');return self
        def stop(self):seen.append('sampler_stop');return {'fixture':'host metadata only'}
    monkeypatch.setattr(diagnostics,'HostSampler',Sampler)
    def setup(*a,**kw):seen.append('cuda_setup_fixture');return 0,2,None,{'fixture':'CPU labelled scaffolding'}
    ctx=SimpleNamespace(runtime=SimpleNamespace(setup=setup),verification=object())
    monkeypatch.setattr(context,'context',lambda:ctx)
    def prefix(*args,**kw):
        seen.append('exact_prefix')
        if fault=='prefix':raise ValueError('labelled prefix failure')
        return {'fixture':'no actual GPU checks in this controller test'}
    monkeypatch.setattr(P,'independent',prefix)
    def compiler(*a,**kw):
        seen.append('compiler')
        if fault=='compiler':raise ValueError('labelled compiler failure')
        return dict(passed=True,fixture='CPU controller scaffolding')
    def profile(*a,**kw):
        seen.append('profile')
        if fault=='profile':raise ValueError('labelled profile failure')
        return dict(passed=True,fixture='CPU controller scaffolding')
    monkeypatch.setattr(P,'compiler',compiler);monkeypatch.setattr(P,'full_profile',profile)
    guard_record=dict(restored=False,installed_source_unchanged=True,fixture='CPU controller scaffolding')
    @contextmanager
    def guard():
        seen.append('guard_enter')
        if fault=='guard':raise ValueError('labelled partitioner preflight failure')
        try:yield guard_record
        finally:guard_record['restored']=True;seen.append('guard_exit')
    guard_policy=P.partitioner_policy().POLICY
    monkeypatch.setattr(P,'partitioner_policy',lambda:SimpleNamespace(overlay=guard,POLICY=guard_policy))
    argv=['--campaign',str(root),'--output',str(output)]
    if fault:
        with pytest.raises(ValueError,match='labelled'):worker.main(argv)
        row=P.checked(output/'rank_0_failure.json')
        assert row['diagnostic_prefix_complete'] is (fault in ('guard','compiler','profile'))
        assert row['authorizes_training'] is False
        if fault=='profile':
            assert row['compiler_qualification_complete'] and not row['compiled_profile_complete']
            assert P.checked(output/'rank_0_compiler_checks.json')['authorizes_training'] is False
    else:
        assert worker.main(argv)==0
        row=P.checked(output/'rank_0_result.json')
        assert row['diagnostic_prefix_complete'] and row['authorizes_training'] is row['production_submission'] is False
        assert seen.index('archived_load')<seen.index('cuda_setup_fixture')<seen.index('exact_prefix')
        assert 'original_sampler' in seen and 'sampler_stop' in seen
        assert ('compiler' in seen)==(stage!='prefix') and ('profile' in seen)==(stage!='prefix')
        assert row['diagnostic_compiler_complete'] is (True if stage!='prefix' else None)
    if stage=='partitioner' and fault not in ('load','prefix','guard'):
        overlay=P.checked(output/'rank_0_partitioner_overlay.json')
        assert overlay['proof']['restored'] and overlay['proof']['installed_source_unchanged']
        assert overlay['authorizes_training'] is overlay['production_submission'] is False
        assert seen.index('exact_prefix')<seen.index('guard_enter')<seen.index('compiler')<seen.index('guard_exit')
        assert seen.index('guard_exit')<seen.index('sampler_stop')
    assert seen[0]=='watchdog'
    assert not (root/'benchmark.json').exists() and not (output/'benchmark.json').exists()
    assert archive_before=={p.relative_to(root).as_posix():P.sha(p) for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('payload',['{"a":1,"a":2}','{"a":NaN}'])
def test_ambiguous_or_nonfinite_authority_is_rejected(payload):
    with pytest.raises(ValueError):P.strict_json(payload)
