"""Compiled scaling software gates; CPU fixtures are not GH200/NCCL evidence."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from scripts import submit_part_ev_relational_compiled_scaling as S
from scripts import diagnose_part_ev_relational_compiled_scaling as D
from tests.test_part_ev_relational_gh_scaling_diagnostic import archived

P=S.P
torch.set_num_threads(2)


def test_stdlib_help_and_frozen_source_closure(archived):
    _,identity,out=archived;S.freeze(identity,out)
    assert P.verify_bundle(out,identity)==P.sha(out/'diagnostic.sha256')
    for root in (S.ROOT/'scripts',out):
        for name in P.FILES[:2]:
            result=subprocess.run([sys.executable,'-B','-S',str(root/name),'--help'],cwd=root,capture_output=True,text=True)
            assert result.returncode==0,result.stderr
    with pytest.raises(FileExistsError):S.freeze(identity,out)
    (out/'part_ev_relational_solver_execution.py').write_text('changed')
    with pytest.raises(ValueError,match='bytes changed'):P.verify_bundle(out,identity)


def test_preview_does_not_write_or_call_remote(archived,monkeypatch,capsys):
    campaign,_,out=archived;monkeypatch.setattr(S,'ROOT',campaign.parents[2])
    monkeypatch.setattr(S.L,'command',lambda *a,**k:pytest.fail('Preview ran remote checks'))
    assert S.main(['--campaign',str(campaign),'--output',str(out)])==0
    record=json.loads(capsys.readouterr().out)
    assert not out.exists() and not record['authorizes_training'] and not record['production_submission']
    assert record['declaration']['execution']['sweeps']==32 and record['declaration']['global_batch']==512


def test_both_requests_preserve_resources_and_generated_shell(archived):
    campaign,identity,out=archived;S.freeze(identity,out)
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path('/bin/bash')
    for w in (1,2):
        request=S.request(out,identity['launch'],w,'123' if w==2 else None)
        assert all(a in request for a in (f'--nodes={w}',f'--ntasks={w}','--ntasks-per-node=1',
            '--gres=gpu:gh200:1','--time=30','--mem=128G','--cpus-per-task=12','--no-requeue'))
        assert ('--dependency=afterok:123' in request)==(w==2)
        text=(out/f'worker_{w}.sh').read_text()
        assert 'diagnose_part_ev_relational_compiled_scaling.py' in text and 'module unload' not in text
        assert 'export CUDA_VISIBLE_DEVICES' not in text and 'unset CUDA_VISIBLE_DEVICES' not in text
        for key,value in S.K.paths().items():assert f'export {key}={value}' in text
        if bash.exists():
            result=subprocess.run([str(bash),'-n',str(out/f'worker_{w}.sh')],capture_output=True,text=True)
            assert result.returncode==0,result.stderr


def test_per_rank_cache_selection_precedes_compiler_and_cannot_collide(tmp_path,monkeypatch):
    monkeypatch.setattr(os,'environ',dict(PATH='unchanged',LD_LIBRARY_PATH='unchanged'))
    caches=[D.configure_caches(tmp_path,w,r) for w,r in ((1,0),(2,0),(2,1))]
    assert len({c['TRITON_CACHE_DIR'] for c in caches})==3
    assert all(Path(v).is_relative_to(tmp_path) for c in caches for v in c.values())
    assert os.environ['PATH']=='unchanged' and os.environ['LD_LIBRARY_PATH']=='unchanged'


def remote_fixture(monkeypatch,identity,*,fault=None):
    calls=[]
    monkeypatch.setattr(S.platform,'system',lambda:'Linux');monkeypatch.setattr(S.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(S.shutil,'disk_usage',lambda _:SimpleNamespace(free=10*2**30))
    def compiler(P,out,env):
        calls.append(['compiler'])
        if fault=='compiler':raise ValueError('native compiler sentinel')
        return S.K.environment(env)
    monkeypatch.setattr(S.S,'compiler_probe',compiler)
    def command(args,**kw):
        calls.append(args)
        if args[0]=='scontrol':return 'PartitionName=tigris State=UP MaxNodes=UNLIMITED'
        if args[0]=='squeue':return ''
        if args[0]==identity['launch']['python']:
            if fault=='timeout':raise subprocess.TimeoutExpired(args,180,output=b'partial stdout',stderr=b'rel_solver_preflight:import_torch\n')
            return json.dumps(dict(environment={} if fault=='environment' else identity['spec']['environment'],
                cuda='labelled CPU metadata fixture',nccl=fault!='nccl',
                compiler_modules={'compile_fx':fault!='compiler_module','backend_registry':True}))
        assert args[0]=='sbatch'
        if '--test-only' in args:
            if fault=='request2' and '--nodes=2' in args:raise RuntimeError('two-node request rejected')
            return ''
        n=sum(a[0]=='sbatch' and '--test-only' not in a for a in calls)
        assert Path(args[-1]).with_name(f'world_{n}_submission_intent.json').exists()
        if fault=='ack1' or fault=='ack2' and n==2:return 'unknown'
        return str(100+n)
    monkeypatch.setattr(S.L,'command',command)
    return calls


def test_all_preflights_precede_both_submissions_and_exact_dependency(archived,monkeypatch):
    _,identity,out=archived;calls=remote_fixture(monkeypatch,identity)
    result=S.queue(identity,out)
    assert result['jobs']=={'1':'101','2':'102'} and not result['production_submission']
    submissions=[i for i,a in enumerate(calls) if a[0]=='sbatch' and '--test-only' not in a]
    checks=[i for i,a in enumerate(calls) if a[:2]==['sbatch','--test-only']]
    assert len(checks)==len(submissions)==2 and max(checks)<min(submissions)
    assert calls[0]==['compiler'] and '--dependency=afterok:101' in calls[submissions[1]]
    assert len(list(out.glob('*submission.json')))==2
    assert 'nccl=torch.distributed.is_nccl_available()' in next(a[-1] for a in calls if a[0]==identity['launch']['python'])


@pytest.mark.parametrize('fault',['compiler','environment','nccl','compiler_module','timeout','request2','ack1','ack2'])
def test_failures_never_create_production_or_blindly_retry(archived,monkeypatch,fault):
    _,identity,out=archived;calls=remote_fixture(monkeypatch,identity,fault=fault)
    with pytest.raises((ValueError,RuntimeError)):S.queue(identity,out)
    submissions=[a for a in calls if a[0]=='sbatch' and '--test-only' not in a]
    assert len(submissions)==(2 if fault=='ack2' else 1 if fault=='ack1' else 0)
    with pytest.raises(FileExistsError):S.queue(identity,out)
    if fault=='timeout':
        saved=json.loads((out/'preflight_runtime_failure.json').read_text())
        assert saved['before_submission'] and saved['last_stage']=='import_torch' and saved['timeout_seconds']==180


def comparison(rtol,atol):
    return dict(actual=0.,reference=0.,maximum_error=0.,maximum_tolerance_ratio=0.,rtol=rtol,atol=atol,elements=1)


def rank_rows(world):
    sweeps=[]
    for dtype,n in [('torch.float64',3)]+[('torch.float32',n) for n in D.E.DECLARATION['sweep_lengths']]:
        double=dtype=='torch.float64'
        value=comparison(1e-8 if double else 2e-4,1e-10 if double else 2e-5)
        grad=comparison(1e-7 if double else 1e-3,1e-9 if double else 2e-4)
        sweeps.append(dict(dtype=dtype,n=n,passed=True,values=[value,value],
            gradients={k:grad for k in ('kernel','log_source','log_target','target_mass')}))
    full=[];distributed=[]
    for amp in (False,True):
        for n in (3,7):
            value=comparison(2e-3 if amp else 2e-4,2e-3 if amp else 2e-5)
            gradients={f'fixture_parameter_{i}':comparison(1e-2 if amp else 1e-3,1e-3 if amp else 2e-4) for i in range(309)}
            common=dict(amp=amp,n=n,passed=True,gradient_tensors=309,gradients=gradients)
            full.append(dict(common,logits=value,loss=value,rng_exact=True))
            distributed.append(dict(common,value=value))
    gpu=dict(name='GH200 labelled metadata fixture',memory=100*2**30,driver='fixture',torch='fixture')
    peers=[dict(rank=i,hostname=f'fixture_node_{i}',gpu=gpu) for i in range(world)]
    rows=[]
    for rank in range(world):
        cases=[]
        for case in P.CASES:
            count=40+int(case in P.DECLARATION['profile_cases'])
            history=[dict(attempt=i+1,loss=2.,skipped=0,scale=65536.,growth_tracker=i+1,lookahead=(i+1)%6,learning_rate=.001) for i in range(count)]
            cases.append(dict(case=case,global_input_sha256=case,local_events=512//world,particles=128,
                identity=dict(initial_sha256='fixture initial',activated_sha256='fixture active',attempts=count,successful_updates=count),
                compiled_blocks=2560,graphs_before_timing=4,graphs_after_profile=4,history=history,
                windows=[dict(steps=10,seconds=10*(1.2+rank/10)) for _ in range(3)],peak_bytes={'reserved':20*2**30}))
        rows.append(dict(schema=P.SCHEMA,rank=rank,world=world,diagnostic_complete=True,authorizes_training=False,
            production_submission=False,peers=peers,evidence_sha256='fixture archive',diagnostic_sha256='fixture frozen source',
            declaration_sha256=P.digest(P.DECLARATION),cases=cases,
            host_compiler=dict(passed=True,policy=D.K.POLICY,compilers={key:dict(path=D.K.paths()[key],
                target=D.K.POLICY['target'],sha256=D.K.POLICY[digest]) for key,digest in (('CC','cc_sha256'),('CXX','cxx_sha256'))}),
            compiler_imports={'passed':True,'backend':'inductor'},
            sweep_qualification=sweeps,full_model_qualification=full,gradients=dict(passed=True,active_tensors=309,cases=distributed),
            normalization={'applicable':False} if world==1 else dict(passed=True,unequal_population=[3,5],
                witnesses={k:comparison(1e-4,1e-5) for k in ('value','input_gradient','weight_gradient','bias_gradient','running_mean','running_var')}),
            joint_overflow=dict(passed=True,records=[{'skipped':0},{'skipped':1}]),qualification_peak_bytes={'reserved':2**30},
            compiler=dict(profile=D.X.PROFILE,backend='inductor',cpu_test=False,compiled_blocks=100,graphs=[{'phase':'qualification'}])))
    return deepcopy(rows)


def test_summary_uses_worst_rank_window_and_compiled_matching_baseline():
    prior=D.summarize(rank_rows(1),1);current=D.summarize(rank_rows(2),2)
    assert all(c['seconds_per_attempt']==pytest.approx(1.3) for c in current['cases'])
    D.compare_baseline(prior,current)
    assert all(c['compute_speedup']==pytest.approx(1.2/1.3) for c in current['cases'])
    assert not current['authorizes_training'] and 'recommendation' not in current


@pytest.mark.parametrize('fault',['missing_rank','wrong_rank','missing_case','source','window','nan','batch','input',
    'replica','history','skip','recompile','no_compile','memory','host_compiler','compiler_sha','overflow','normalization','gradient','numeric'])
def test_summary_rejects_incomplete_or_misleading_evidence(fault):
    rows=rank_rows(2);r=rows[1];c=r['cases'][0]
    if fault=='missing_rank':rows.pop()
    elif fault=='wrong_rank':r['rank']=0
    elif fault=='missing_case':r['cases'].pop()
    elif fault=='source':r['diagnostic_sha256']='changed'
    elif fault=='window':c['windows'].pop()
    elif fault=='nan':c['windows'][0]['seconds']=float('nan')
    elif fault=='batch':c['local_events']=512
    elif fault=='input':c['global_input_sha256']='changed'
    elif fault=='replica':c['identity']['activated_sha256']='changed'
    elif fault=='history':c['history'].pop()
    elif fault=='skip':c['history'][10]['skipped']=1
    elif fault=='recompile':c['graphs_after_profile']+=1
    elif fault=='no_compile':c['compiled_blocks']=0
    elif fault=='memory':c['peak_bytes']['reserved']=100*2**30
    elif fault=='host_compiler':r['host_compiler']['passed']=False
    elif fault=='compiler_sha':r['host_compiler']['compilers']['CC']['sha256']='changed'
    elif fault=='overflow':r['joint_overflow']['records'][1]['skipped']=0
    elif fault=='normalization':r['normalization']['unequal_population']=[4,4]
    elif fault=='gradient':r['gradients']['cases'][0]['gradients'].pop('fixture_parameter_0')
    elif fault=='numeric':r['full_model_qualification'][0]['gradients']['fixture_parameter_0']['maximum_tolerance_ratio']=1.01
    with pytest.raises(ValueError):D.summarize(rows,2)


def test_baseline_must_reconstruct_from_unchanged_rank_metadata(tmp_path):
    raw=rank_rows(1);P.write_new(tmp_path/'world_1_rank_0.json',raw[0]);summary=D.summarize(raw,1)
    summary['rank_reports']={'0':dict(file='world_1_rank_0.json',sha256=P.sha(tmp_path/'world_1_rank_0.json'))}
    P.write_new(tmp_path/'world_1_summary.json',summary)
    assert D.load_baseline(tmp_path)==summary
    changed=deepcopy(summary);changed['cases'][0]['seconds_per_attempt']=.01
    (tmp_path/'world_1_summary.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='reconstructed'):D.load_baseline(tmp_path)


def test_summary_publication_authenticates_raw_rank_bytes_and_retains_failure(tmp_path):
    rows=rank_rows(1);path=tmp_path/'world_1_rank_0.json';P.write_new(path,rows[0])
    changed=deepcopy(rows[0]);changed['cases'][0]['history'][0]['loss']=.01;path.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='gathered evidence'):D.publish_summary(tmp_path,rows,1)
    report=json.loads((tmp_path/'world_1_summary_failure.json').read_text())
    assert not report['diagnostic_complete'] and not report['authorizes_training']
    assert not (tmp_path/'world_1_summary.json').exists()


def test_real_cpu_aot_compiled_local_against_eager_global_all_parameter_gradients():
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_relational_template import model as M,runtime as R,matching
    seed_everything(101);base=M.build_model(trim=False,checkpointed=True)
    spec={'initial_parameter_sha256':{'candidate':R.parameter_digest(base)}};del base
    before=matching._outer;execution=D.X.Execution(backend='aot_eager',cpu_test=True)
    report=D.gradient_probe(spec,torch.device('cpu'),0,1,execution)
    assert report['passed'] and report['active_tensors']==309 and execution.graphs
    assert len(report['cases'])==4 and all(r['gradient_tensors']==309 for r in report['cases'])
    assert matching._outer is before and report['optimizer_updates']==0


def test_failed_compiled_case_preserves_actual_ranger_progress(tmp_path,monkeypatch):
    from part_ev_relational_template import runtime as R,matching
    from part_ev_fullscale.optimizer import Ranger
    from part_ev_screen import data
    base=torch.nn.Linear(3,2);opt=Ranger(base.parameters());scaler=torch.amp.GradScaler('cpu',enabled=False)
    raw=({'x':torch.ones(512,3)},{'y':torch.arange(512)%2},{})
    monkeypatch.setattr(R,'fixed_batch',lambda *a:raw)
    monkeypatch.setattr(R,'tensors',lambda *a:([torch.ones(4,3)],torch.tensor([0,1,0,1])))
    monkeypatch.setattr(R,'input_health',lambda *a:None)
    monkeypatch.setattr(data,'batch_fingerprint',lambda *a:'labelled CPU fixture')
    monkeypatch.setattr(D.D,'fresh',lambda *a:(base,base,opt,scaler,dict(initial_sha256='cpu',activated_sha256='cpu')))
    for name in ('synchronize','reset_peak_memory_stats'):monkeypatch.setattr(torch.cuda,name,lambda *a:None)
    step=D.D.step
    def fail(*args):
        if args[-2]==12:raise RuntimeError('measured compiled sentinel')
        return step(*args)
    monkeypatch.setattr(D.D,'step',fail);before=matching._outer
    with pytest.raises(RuntimeError,match='measured compiled sentinel'):
        D.run_case({},torch.device('cpu'),0,1,'ordinary',D.X.Execution(backend='eager',cpu_test=True),tmp_path)
    saved=json.loads((tmp_path/'world_1_rank_0_ordinary_failure.json').read_text())
    assert saved['phase']=='measured' and len(saved['history'])==12 and matching._outer is before
    assert all(int(v['step'])==12 for v in opt.inner.state.values()) and not saved['authorizes_training']


def test_allocated_host_failure_retains_report_before_any_CUDA_stage(archived,monkeypatch):
    campaign,identity,out=archived;S.freeze(identity,out)
    monkeypatch.setattr(D,'__file__',str(out/P.FILES[1]));monkeypatch.setenv('SLURM_PROCID','0')
    for key in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):monkeypatch.setenv(key,'fixture previous cache')
    def fail(env):raise D.K.ToolchainError('compiler sentinel',dict(passed=False,authorizes_training=False))
    monkeypatch.setattr(D.K,'probe',fail)
    monkeypatch.setattr(D.D,'setup',lambda *a:pytest.fail('Host failure reached CUDA'))
    with pytest.raises(D.K.ToolchainError):D.main(['--campaign',str(campaign),'--output',str(out),'--world','1'])
    row=json.loads((out/'world_1_rank_0.json').read_text())
    assert row['phase']=='host_compiler' and not row['diagnostic_complete'] and not row['authorizes_training']
