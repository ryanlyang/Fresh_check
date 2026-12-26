"""Compiler-stage observers: CPU/AOT, synthetic records and fake Slurm only."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import pytest
from tests.test_part_ev_relational_prefix_diagnostic import P,S,fixture,ROOT


def test_compiler_stage_keeps_resource_caps_and_is_separately_bound(tmp_path):
    root,identity=fixture(tmp_path);output=tmp_path/'compiler';row=S.freeze(output,identity,'compiler')
    assert P.validate_bundle(output,identity)==row
    assert row['schema']!=P.SCHEMA and row['diagnostic_stage']=='compiler'
    assert row['declaration']['diagnostic_bytes']==2**30
    assert row['declaration']['compiler_cache_bytes']==512*2**20
    req=row['request']
    assert '--job-name=evrel_compile_diag' in req and '--time=30' in req
    assert '--gres=gpu:a100:2' in req and '--cpus-per-task=8' in req and '--mem=128G' in req
    assert row['authorizes_training'] is row['production_submission'] is False
    assert not (root/'benchmark.json').exists()


@pytest.mark.parametrize('fault',['stage','declaration','request'])
def test_changed_or_mismatched_stage_never_submits(tmp_path,monkeypatch,fault):
    root,identity=fixture(tmp_path);output=tmp_path/'compiler';row=S.freeze(output,identity,'compiler');row.pop('content_hash')
    if fault=='stage':row['diagnostic_stage']='prefix'
    if fault=='declaration':row['declaration']['compiler_cache_bytes']+=1
    if fault=='request':row['request'][row['request'].index('--time=30')]='--time=300'
    P.write(output/'request.json',P.hashed(row))
    monkeypatch.setattr(S.subprocess,'check_output',lambda *a,**k:pytest.fail('Mismatched request reached sbatch'))
    with pytest.raises(ValueError):S.submit(output,identity,{},'compiler')
    assert not (output/'submission.json').exists()


def test_original_case_records_are_mirrored_and_incomplete_cases_reject(tmp_path):
    records=[];value=dict(n=3,dtype='torch.float64',passed=False)
    with P.Trace(tmp_path,0,'local',{},watchdog=False,decl=P.declaration('compiler')) as trace:
        rows=P.CaseRows(records,trace,'compiler.sweeps')
        rows.append(value);value['passed']=True;rows.close()
        assert rows[0] is records[0] is value
        bad=P.CaseRows([],trace,'compiler.bad');bad.append(dict(n=7,passed=False))
        with pytest.raises(ValueError,match='did not pass'):bad.close()
    r=P.checked(tmp_path/'rank_0_progress.json')
    assert any(x['event']=='failed' and x['stage']=='compiler.bad.fp32.n7' for x in r['events'])


def fake_session(output):
    execution=SimpleNamespace(graphs=[])
    def backend(g,inputs):execution.graphs.append(dict(code=g.code));return lambda *args:args
    execution.audited_backend=backend
    class Session:
        def __init__(self):self.execution=execution;self.output=output
        @contextmanager
        def eager_reference(self):yield
        def evidence(self):return dict(fixture='CPU scaffold only',authorizes_training=False)
    return Session()


def fake_graph():return SimpleNamespace(code='return inputs',graph=SimpleNamespace(nodes=[1,2]))


@pytest.mark.parametrize('failure',[False,True])
def test_archived_compiler_entrypoint_retains_original_case_arguments_and_restores(tmp_path,monkeypatch,failure):
    from scripts import diagnose_part_ev_relational_solver_efficiency as E
    from scripts import diagnose_part_ev_relational_compiled_scaling as G
    from part_ev_relational_compiled_sporc import verification as V
    calls=[];session=fake_session(tmp_path);backend=session.execution.audited_backend
    def sweeps(execution,device,rows=None):
        calls.append(('sweeps',execution,device))
        for n in (3,7):
            row=dict(n=n,dtype='torch.float64',passed=False);rows.append(row)
            execution.audited_backend(fake_graph(),[])
            if failure and n==7:raise ValueError('labelled compile failure')
            row.update(passed=True,fixture='same record object')
        return rows
    def model(spec,device,execution,rows=None):
        calls.append(('model',spec,device))
        row=dict(n=3,amp=False,passed=False);rows.append(row);row['passed']=True;return rows
    def gradients(spec,device,rank,world,execution,records=None):
        calls.append(('gradients',rank,world))
        row=dict(n=7,amp=True,passed=False);records.append(row);row['passed']=True
        return dict(passed=True,cases=records,fixture='CPU scaffold')
    monkeypatch.setattr(E,'sweep_qualification',sweeps)
    monkeypatch.setattr(E,'full_model_qualification',model)
    monkeypatch.setattr(G,'gradient_probe',gradients)
    ctx=SimpleNamespace(verification=V,protocol=P)
    with P.Trace(tmp_path,0,'local',{},watchdog=False,decl=P.declaration('compiler')) as trace:
        if failure:
            with pytest.raises(ValueError,match='labelled compile failure'):P.compiler(trace,ctx,{'fixture':True},None,0,2,session)
            assert (tmp_path/'probes/compiler_qualification_failure_local_rank_0.json').exists()
        else:
            result=P.compiler(trace,ctx,{'fixture':True},None,0,2,session)
            assert result['passed'] and len(result['sweep_qualification'])==2
            assert result['sweep_qualification'][0]['fixture']=='same record object'
            assert type(result['gradients']['cases']) is list
            assert [r[0] for r in calls]==['sweeps','model','gradients']
    assert E.sweep_qualification is sweeps and E.full_model_qualification is model and G.gradient_probe is gradients
    assert session.execution.audited_backend is backend
    events=P.checked(tmp_path/'rank_0_progress.json')['events']
    assert any(r['stage'].startswith('compiler.backend_build.') and r['event']=='begin' for r in events)


@pytest.mark.parametrize('failure',[False,True])
def test_full_profile_keeps_original_eleven_attempts_and_restores_step(tmp_path,failure):
    calls=[]
    def step(*args,**kw):calls.append(args[6]);return {'original':args[6]}
    ctx=SimpleNamespace(runtime=SimpleNamespace(step=step));session=fake_session(tmp_path)
    def profile(ctx,device,rank,world):
        for i in range(11):
            result=ctx.runtime.step(None,None,None,None,None,None,i,world)
            assert result=={'original':i}
            if failure and i==2:raise ValueError('labelled profile failure')
        return dict(passed=True,fixture='CPU scaffold only')
    with P.Trace(tmp_path,0,'local',{},watchdog=False,decl=P.declaration('compiler')) as trace:
        if failure:
            with pytest.raises(ValueError,match='labelled'):P.full_profile(trace,ctx,profile,None,0,2,session)
            assert calls==[0,1,2]
        else:
            assert P.full_profile(trace,ctx,profile,None,0,2,session)['passed']
            assert calls==list(range(11))
    assert ctx.runtime.step is step


def test_real_cpu_AOT_sweeps_keep_all_archived_value_and_gradient_comparisons(tmp_path,monkeypatch):
    import torch
    from scripts import diagnose_part_ev_relational_solver_efficiency as E
    from scripts import diagnose_part_ev_relational_compiled_scaling as G
    from part_ev_relational_compiled_sporc import execution as X,verification as V
    torch.set_num_threads(2)
    original_sweeps=E.sweep_qualification
    # Only sweeps are genuine CPU/AOT numeric evidence here. Full-model/DDP
    # methods are labelled scaffolding, not substitutes for CUDA qualification.
    def models(spec,device,execution,rows=None):
        r=dict(n=3,amp=False,passed=True,fixture='CPU scaffold');rows.append(r);return rows
    def gradients(spec,device,rank,world,execution,records=None):
        r=dict(n=7,amp=True,passed=True,fixture='CPU scaffold');records.append(r)
        return dict(passed=True,cases=records)
    monkeypatch.setattr(E,'full_model_qualification',models);monkeypatch.setattr(G,'gradient_probe',gradients)
    ctx=SimpleNamespace(verification=V,protocol=P)
    with P.Trace(tmp_path,0,'local',{},watchdog=False,decl=P.declaration('compiler')) as trace:
        with X.Session(tmp_path,backend='aot_eager',cpu_test=True) as session:
            row=P.compiler(trace,ctx,{'fixture':'no GPU admission'},torch.device('cpu'),0,1,session)
    assert E.sweep_qualification is original_sweeps
    assert [(r['dtype'],r['n']) for r in row['sweep_qualification']]==[
        ('torch.float64',3)]+[('torch.float32',n) for n in (1,2,3,7,17,65,97,128)]
    assert all(r['passed'] and len(r['gradients'])==4 for r in row['sweep_qualification'])
    assert row['execution']['compiler']['cpu_test'] is True and row['world_size']==1


def test_compiler_mode_plan_remains_read_only_and_help_is_stdlib(tmp_path,monkeypatch,capsys):
    root,_=fixture(tmp_path);repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(S,'ROOT',repo)
    output=repo/'diagnostics/compiler'
    assert S.main(['--mode','plan','--stage','compiler','--campaign',str(root),'--output',str(output)])==0
    assert not output.exists() and 'evrel_compile_diag' in capsys.readouterr().out
    r=subprocess.run([sys.executable,'-B','-S',str(ROOT/'scripts/submit_part_ev_relational_prefix.py'),'--help'],capture_output=True,text=True)
    assert r.returncode==0 and '--stage {prefix,compiler,partitioner}' in r.stdout


@pytest.mark.parametrize('error',[FileNotFoundError,PermissionError])
def test_live_compiler_storage_scan_handles_atomic_rename_but_preserves_other_errors(tmp_path,monkeypatch,error):
    class Transient:
        def is_symlink(self):return False
        def is_file(self):return True
        def stat(self):raise error('labelled transient cache entry')
    monkeypatch.setattr(Path,'rglob',lambda *a:[Transient()])
    if error is FileNotFoundError:assert P.space(tmp_path,P.declaration('compiler'))==0
    else:
        with pytest.raises(PermissionError):P.space(tmp_path,P.declaration('compiler'))
