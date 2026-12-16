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
            return json.dumps(dict(environment={} if environment_changed else identity['spec']['environment'],cuda='fixture',inductor=True))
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
