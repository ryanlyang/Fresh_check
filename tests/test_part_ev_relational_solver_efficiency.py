"""Non-admitting paired diagnostic: source closure, transactions and comparisons."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from scripts import submit_part_ev_relational_solver_efficiency as S
from scripts import diagnose_part_ev_relational_solver_efficiency as D
from scripts import submit_part_ev_relational_gh_scaling_diagnostic as L
from tests.test_part_ev_relational_gh_scaling_diagnostic import archived

P=L.policy()


def legacy(monkeypatch):
    original=S.local
    monkeypatch.setattr(S,'local',lambda name:L if name=='submit_part_ev_relational_gh_scaling_diagnostic' else original(name))
    # These transaction/runtime tests isolate the earlier host compiler boundary.
    # Its real failure and ordering cases are in the toolchain-specific suite.
    monkeypatch.setattr(S,'compiler_probe',lambda P,output,env:original('part_ev_relational_compiler_toolchain').environment(env))


def test_cli_help_imports_no_torch():
    for name in S.FILES[:2]:
        result=subprocess.run([sys.executable,'-B','-S',str(S.ROOT/'scripts'/name),'--help'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        assert '--campaign' in result.stdout


def test_preview_is_read_only_and_never_calls_scheduler(archived,monkeypatch,capsys):
    campaign,identity,out=archived;monkeypatch.setattr(S,'ROOT',campaign.parents[2]);legacy(monkeypatch)
    monkeypatch.setattr(L,'command',lambda *a,**kw:pytest.fail('Preview called scheduler'))
    assert S.main(['--campaign',str(campaign),'--output',str(out)])==0
    row=json.loads(capsys.readouterr().out)
    assert not row['authorizes_training'] and not out.exists()


def test_one_gpu_request_preserves_resources_and_has_no_dispatch(archived):
    campaign,identity,out=archived;args=S.request(out,identity['launch']);text=S.worker_text(campaign,out,identity['launch'])
    for item in ('--nodes=1','--ntasks=1','--ntasks-per-node=1','--gres=gpu:gh200:1','--time=30','--mem=128G','--cpus-per-task=12'):
        assert item in args
    assert 'dispatch' not in text and 'diagnose_part_ev_relational_solver_efficiency.py' in text
    assert 'TORCHINDUCTOR_CACHE_DIR=' in text and 'TRITON_CACHE_DIR=' in text
    assert 'export CUDA_VISIBLE_DEVICES' not in text and 'unset CUDA_VISIBLE_DEVICES' not in text
    for key,value in S.local('part_ev_relational_compiler_toolchain').paths().items():
        assert 'export '+key+'='+value in text
    assert 'module unload' not in text and 'spack load' not in text
    assert D.DECLARATION['global_batch']==512 and D.DECLARATION['particles']==128
    assert D.DECLARATION['windows']==[10,10,10] and D.DECLARATION['execution']['sweeps']==32


def test_worker_uses_new_program_even_with_shell_sensitive_owned_path(archived):
    campaign,identity,out=archived;out=out.parent/"diagnostic with ' quote"
    text=S.worker_text(campaign,out,identity['launch'])
    assert 'diagnose_part_ev_relational_solver_efficiency.py' in text
    assert 'diagnose_part_ev_relational_gh_scaling.py' not in text


def test_frozen_bundle_is_complete_bounded_and_never_overwrites(archived):
    campaign,identity,out=archived;before={n:P.sha(campaign/n) for n in identity['evidence_files_sha256']}
    row=S.freeze(identity,out)
    assert row['declaration']==D.DECLARATION and not row['authorizes_training']
    assert set(row['diagnostic_sources_sha256'])==set(S.FILES)
    for line in (out/'diagnostic.sha256').read_text().splitlines():
        sha,name=line.split('  ');assert P.sha(out/name)==sha
    assert b'\r\n' not in (out/'worker.sh').read_bytes()
    assert {n:P.sha(campaign/n) for n in before}==before
    with pytest.raises(FileExistsError):S.freeze(identity,out)
    assert D.space(out)<D.DECLARATION['diagnostic_budget_bytes']
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path('/bin/bash')
    if bash.exists():
        result=subprocess.run([str(bash),'-n',str(out/'worker.sh')],capture_output=True,text=True)
        assert result.returncode==0,result.stderr


def test_frozen_diagnostic_runs_help_without_live_scripts(archived):
    _,identity,out=archived;S.freeze(identity,out)
    for name in S.FILES[:2]:
        result=subprocess.run([sys.executable,'-B','-S',str(out/name),'--help'],cwd=out,capture_output=True,text=True)
        assert result.returncode==0,result.stderr


def test_preflight_then_exactly_one_diagnostic_submission(archived,monkeypatch):
    _,identity,out=archived;legacy(monkeypatch);calls=[]
    monkeypatch.setattr(S,'preflight',lambda *args:calls.append('preflight') or {})
    monkeypatch.setattr(L,'command',lambda args,**kw:calls.append(args) or '1439999')
    row=S.queue(identity,out)
    assert calls[0]=='preflight' and len(calls)==2
    assert row['job_id']=='1439999' and not row['authorizes_training'] and not row['production_submission']
    assert json.loads((out/'submission_intent.json').read_text())['status']=='unknown'
    with pytest.raises(FileExistsError):S.queue(identity,out)
    assert len(calls)==2


@pytest.mark.parametrize('fault',['preflight','timeout','unknown_ack'])
def test_failures_retain_intent_and_block_blind_retry(archived,monkeypatch,fault):
    _,identity,out=archived;legacy(monkeypatch);calls=[]
    def preflight(*a):
        if fault=='preflight':raise ValueError('preflight sentinel')
        return {}
    def command(args,**kw):
        calls.append(args)
        if fault=='timeout':raise subprocess.TimeoutExpired(args,180)
        return 'unrecognized'
    monkeypatch.setattr(S,'preflight',preflight);monkeypatch.setattr(L,'command',command)
    with pytest.raises((ValueError,subprocess.TimeoutExpired)):S.queue(identity,out)
    assert len(calls)==(0 if fault=='preflight' else 1)
    assert (out/'submission_intent.json').exists()==(fault!='preflight')
    assert not (out/'submission.json').exists()
    with pytest.raises(FileExistsError):S.queue(identity,out)


@pytest.mark.parametrize('environment_changed',[False,True])
def test_actual_preflight_order_and_environment_guard(archived,monkeypatch,environment_changed):
    _,identity,out=archived;S.freeze(identity,out);legacy(monkeypatch);calls=[]
    monkeypatch.setattr(S.platform,'system',lambda:'Linux');monkeypatch.setattr(S.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(S.shutil,'disk_usage',lambda _:SimpleNamespace(free=10*2**30))
    def command(args,**kw):
        calls.append(args)
        if args[0]=='scontrol':return 'PartitionName=tigris State=UP'
        if args[0]=='squeue':return ''
        if args[0]==identity['launch']['python']:
            return json.dumps(dict(environment={} if environment_changed else identity['spec']['environment'],cuda='fixture',
                compiler_modules=dict(compile_fx=True,backend_registry=True)))
        assert args[:2]==['sbatch','--test-only'];return ''
    monkeypatch.setattr(L,'command',command)
    if environment_changed:
        with pytest.raises(ValueError,match='compatibility'):S.preflight(identity,out)
        assert not any(a[0]=='sbatch' for a in calls)
    else:
        S.preflight(identity,out)
        assert calls[-1][:2]==['sbatch','--test-only'] and len(calls)==4


def pair():
    identity=dict(initial_sha256='original',activated_sha256='active',attempts=2,successful_updates=2)
    history=[dict(attempt=i,skipped=0,scale=65536.,growth_tracker=i,lookahead=i,learning_rate=.001,loss=2.-.1*i) for i in (1,2)]
    return dict(case='ordinary',global_input_sha256='fixed',identity=identity,history=history,seconds_per_attempt=2.)


@pytest.mark.parametrize('fault',['input','initial','attempts','scale','skip','loss','lookahead','lr','missing'])
def test_pair_comparison_cannot_hide_changed_compute_or_learning(fault):
    a=pair();b=deepcopy(a)
    if fault=='input':b['global_input_sha256']='changed'
    elif fault=='initial':b['identity']['initial_sha256']='changed'
    elif fault=='attempts':b['identity']['attempts']=3
    elif fault=='missing':b['history'].pop()
    else:b['history'][0][{'skip':'skipped','lr':'learning_rate'}.get(fault,fault)]+=1
    with pytest.raises((ValueError,AssertionError)):D.compare_pair(a,b)


def test_pair_has_no_production_projection_and_counts_worst_window_ratio():
    a=pair();b=deepcopy(a);b['seconds_per_attempt']=1.5
    row=D.compare_pair(a,b)
    assert row['compute_speedup']==pytest.approx(4/3) and row['passed']
    assert 'recommendation' not in row and D.DECLARATION['authorizes_training'] is False


def test_owned_compiler_storage_remains_inside_original_budget(tmp_path,monkeypatch):
    (tmp_path/'compiler_cache').mkdir();(tmp_path/'compiler_cache/kernel').write_bytes(b'123456789')
    monkeypatch.setitem(D.DECLARATION,'diagnostic_budget_bytes',8)
    with pytest.raises(ValueError,match='512-MiB'):D.space(tmp_path)


def test_failed_measured_arm_keeps_real_ranger_attempt_history(tmp_path,monkeypatch):
    import torch
    from part_ev_fullscale.optimizer import Ranger
    from part_ev_relational_template import runtime as R
    from scripts import part_ev_relational_solver_execution as X
    # Reduced CPU optimizer fixture for failure retention, never GPU evidence.
    base=torch.nn.Linear(3,2);opt=Ranger(base.parameters());scaler=torch.amp.GradScaler('cpu',enabled=False)
    monkeypatch.setattr(R,'fixed_batch',lambda *a:('labelled_cpu_fixture',))
    monkeypatch.setattr(R,'tensors',lambda *a:([torch.ones(4,3)],torch.tensor([0,1,0,1])))
    import part_ev_screen.data as data
    monkeypatch.setattr(data,'batch_fingerprint',lambda *a:'labelled_cpu_fixture')
    monkeypatch.setattr(D.D,'fresh',lambda *a:(base,base,opt,scaler,dict(initial_sha256='cpu',activated_sha256='cpu')))
    for name in ('synchronize','reset_peak_memory_stats'):monkeypatch.setattr(torch.cuda,name,lambda *a:None)
    original=D.D.step
    def fail_after_two_measured(*args):
        if args[-2]==12:raise RuntimeError('measured sentinel')
        return original(*args)
    monkeypatch.setattr(D.D,'step',fail_after_two_measured)
    with pytest.raises(RuntimeError,match='measured sentinel'):
        D.run_case({},torch.device('cpu'),X.Execution(backend='eager',cpu_test=True),tmp_path,'ordinary',False)
    row=json.loads((tmp_path/'ordinary_eager_failure.json').read_text())
    assert row['phase']=='measured' and len(row['history'])==12 and opt.step_counter==0
    assert all(int(state['step'])==12 for state in opt.inner.state.values())
    assert not row['complete'] and not row['authorizes_training'] and not row['production_submission']
    assert row['history'][-1]['attempt']==12 and 'measured sentinel' in row['error']


def test_compiler_metadata_probe_never_executes_packages(tmp_path):
    for name in ('_inductor','_dynamo','_dynamo/backends'):
        p=tmp_path/name;p.mkdir(parents=True,exist_ok=True)
        (p/'__init__.py').write_text("raise AssertionError('package was executed')\n")
    (tmp_path/'_inductor/compile_fx.py').write_text("raise AssertionError('compiler imported')\n")
    (tmp_path/'_dynamo/backends/registry.py').write_text("raise AssertionError('registry imported')\n")
    assert S.compiler_modules([str(tmp_path)])==dict(compile_fx=True,backend_registry=True)
    (tmp_path/'_inductor/compile_fx.py').unlink()
    assert S.compiler_modules([str(tmp_path)])==dict(compile_fx=False,backend_registry=True)
    probe=S.environment_probe()
    assert 'from torch._inductor' not in probe and 'lookup_backend(' not in probe
    assert 'rel_solver_preflight:' in probe and 'runtime_environment()' in probe


def test_generated_probe_runs_as_stdlib_child_without_loading_compiler(tmp_path):
    root=tmp_path/'torch';root.mkdir()
    (root/'__init__.py').write_text("version=type('Version',(),{'cuda':'metadata_fixture'})()\n")
    for name in ('_inductor','_dynamo','_dynamo/backends'):
        p=root/name;p.mkdir(parents=True,exist_ok=True)
        (p/'__init__.py').write_text("raise AssertionError('compiler package executed on preflight')\n")
    for name in ('_inductor/compile_fx.py','_dynamo/backends/registry.py'):
        (root/name).write_text("raise AssertionError('compiler executed on preflight')\n")
    package=tmp_path/'part_ev_relational_template';package.mkdir()
    (package/'__init__.py').write_text('')
    (package/'protocol.py').write_text("def runtime_environment():return {'fixture':'metadata_only_not_GPU_evidence'}\n")
    env=os.environ.copy();env['PYTHONPATH']=str(tmp_path);env['PYTHONNOUSERSITE']='1'
    child=subprocess.run([sys.executable,'-B','-S','-c',S.environment_probe()],cwd=tmp_path,
        env=env,capture_output=True,text=True,timeout=30)
    assert child.returncode==0,child.stderr
    row=json.loads(child.stdout)
    assert row['compiler_modules']==dict(compile_fx=True,backend_registry=True)
    assert row['environment']=={'fixture':'metadata_only_not_GPU_evidence'}
    assert child.stderr.splitlines()==['rel_solver_preflight:'+stage for stage in
        ('import_torch','import_runtime_metadata','runtime_environment','compiler_module_metadata','complete')]


def test_runtime_timeout_retains_last_marker_before_any_submission(archived,monkeypatch):
    _,identity,out=archived;legacy(monkeypatch);calls=[]
    monkeypatch.setattr(S.platform,'system',lambda:'Linux');monkeypatch.setattr(S.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(S.shutil,'disk_usage',lambda _:SimpleNamespace(free=10*2**30))
    def command(args,**kwargs):
        calls.append(args)
        if args[0]=='scontrol':return 'PartitionName=tigris State=UP'
        if args[0]=='squeue':return ''
        raise subprocess.TimeoutExpired(args,180,output=b'',stderr=b'rel_solver_preflight:import_torch\n')
    monkeypatch.setattr(L,'command',command)
    with pytest.raises(RuntimeError,match='before job submission; last stage: import_torch'):S.queue(identity,out)
    failed=json.loads((out/'preflight_runtime_failure.json').read_text())
    assert failed['last_stage']=='import_torch' and failed['timeout_seconds']==180
    assert failed['before_submission'] and not failed['authorizes_training']
    assert not any(args[0]=='sbatch' for args in calls)
    assert not (out/'submission_intent.json').exists() and not (out/'submission.json').exists()
    with pytest.raises(FileExistsError):S.queue(identity,out)


def test_missing_compiler_package_still_blocks_submission(archived,monkeypatch):
    _,identity,out=archived;legacy(monkeypatch);calls=[]
    monkeypatch.setattr(S.platform,'system',lambda:'Linux');monkeypatch.setattr(S.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(S.shutil,'disk_usage',lambda _:SimpleNamespace(free=10*2**30))
    def command(args,**kwargs):
        calls.append(args)
        if args[0]=='scontrol':return 'PartitionName=tigris State=UP'
        if args[0]=='squeue':return ''
        return json.dumps(dict(environment=identity['spec']['environment'],cuda='fixture',
            compiler_modules=dict(compile_fx=False,backend_registry=True)))
    monkeypatch.setattr(L,'command',command)
    with pytest.raises(ValueError,match='package/runtime compatibility'):S.queue(identity,out)
    assert not json.loads((out/'preflight_runtime.json').read_text())['passed']
    assert not any(args[0]=='sbatch' for args in calls) and not (out/'submission_intent.json').exists()


def test_allocated_compiler_import_failure_blocks_every_numerical_and_timing_stage(archived,monkeypatch):
    import torch
    from part_ev_relational_template import protocol as original
    campaign,identity,out=archived;S.freeze(identity,out)
    monkeypatch.setattr(D,'__file__',str(out/'diagnose_part_ev_relational_solver_efficiency.py'))
    monkeypatch.setattr(original,'load_launch',lambda *a,**kw:identity['launch'])
    monkeypatch.setattr(original,'runtime_environment',lambda:identity['spec']['environment'])
    monkeypatch.setattr(D,'host_compiler_check',lambda:dict(passed=True,fixture='isolated CPU stage; not compiler qualification'))
    monkeypatch.setattr(D.D,'setup',lambda *a:(torch.device('cpu'),[{'fixture':'not_GPU_evidence'}]))
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda *a:None)
    def fail():raise ImportError('compiler import sentinel')
    monkeypatch.setattr(D,'compiler_imports',fail)
    for name in ('sweep_qualification','full_model_qualification','run_case'):
        monkeypatch.setattr(D,name,lambda *a,**kw:pytest.fail('Compiler failure bypassed'))
    before=list(sys.path)
    try:
        with pytest.raises(ImportError,match='compiler import sentinel'):
            D.main(['--campaign',str(campaign),'--output',str(out)])
    finally:sys.path[:]=before
    row=json.loads((out/'solver_efficiency.json').read_text())
    assert row['phase']=='compiler_imports' and not row['diagnostic_complete'] and not row['authorizes_training']
    assert not row['cases'] and 'compiler import sentinel' in row['error']
