"""Local software evidence for the isolated compiled two-node variant.

CPU AOT, synthetic metadata and fake Slurm are labelled fixtures, never GH200
production admission or proof that the real two-node recovery gates passed.
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import subprocess
import sys

import pytest
import torch
from part_ev_relational_template_gh200.context import Context
from part_ev_relational_template_gh200 import config as C,protocol as P,submission as S,execution as X
from part_ev_relational_template_gh200 import model as M,evidence as E,verification as V
from part_ev_relational_template import matching,runtime as native_runtime
from part_ev_relational_template.config import recipe as native_recipe
from scripts import submit_part_ev_relational_template_gh200 as CLI

torch.set_num_threads(2)


def launch(output):
    return dict(schema=C.SCHEMA,science_sha256=C.science_hash(),repo=str(output.parents[2]),output=str(output),
        resources=C.PLATFORM,policy=C.POLICY,tasks=[C.TASK],python=sys.executable,account='fixture-account',
        platform='tigris',auto_production=True,max_train_hours=480,max_evaluate_hours=24,
        allocation_limit_hours=480,single_training_allocation=True,production_walltime_minutes=28800,
        environment={'fixture':'not hardware'},storage_policy='owned_remaining_plus_reserve_v1',content_hash='a'*64)


def plan():
    return P.hashed(dict(authorizes_training=True,tasks=[C.TASK],recommendation=dict(segments=1,
        continuation_attempt_boundaries=[0,1000000],train_allocations_minutes=[28800],evaluate_hours=2,train_hours=440)))


def test_model_and_optimization_are_unchanged_with_declared_rank_adaptation():
    from part_ev_relational_template.model import build_model
    base=M.build_model();reference=build_model()
    assert native_runtime.parameter_digest(base)==native_runtime.parameter_digest(reference)
    assert sum(p.numel() for p in base.parameters())==2358233 and len(list(base.parameters()))==309
    assert all(isinstance(m,torch.nn.SyncBatchNorm) for m in base.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
    allowed={'workers_per_rank','ddp_batchnorm','ddp_trimming','ddp_schedule_adaptation','validation_stream','startup_rng'}
    assert {k:v for k,v in C.recipe().items() if k not in allowed}=={k:v for k,v in native_recipe().items() if k not in allowed}
    assert C.recipe()['global_batch_size']==512 and C.recipe()['total_steps']==1000000
    assert C.SCIENCE['architecture']['outer_updates']==8 and C.SCIENCE['architecture']['sweeps']==32


def test_real_precision_audit_then_compiled_AOT_with_all_gradients_and_restoration(tmp_path):
    from part_ev_relational_template_gh200.precision import audit_precision,backward_phase
    from part_ev_relational_template.observations import collect
    base=M.build_model(trim=False,checkpointed=True);V.activate(base);base.eval()
    xs,y=native_runtime.tensors(native_runtime.fixed_batch(2,3),torch.device('cpu'))
    original=matching._outer
    with X.Session(tmp_path,backend='aot_eager',cpu_test=True) as session:
        with collect(True),audit_precision(base,expected_dtype=torch.float32) as audit:
            reference=base(*xs)
            with backward_phase():torch.nn.functional.cross_entropy(reference.float(),y).backward()
        gradients={n:p.grad.clone() for n,p in base.named_parameters()}
        assert audit['passed'] and session.audited_eager_outer_calls>0 and session.backend_calls==0
        base.zero_grad(set_to_none=True)
        before=torch.get_rng_state().clone()
        with collect(True):
            result=base(*xs);torch.nn.functional.cross_entropy(result.float(),y).backward()
        torch.testing.assert_close(result,reference,rtol=2e-4,atol=2e-5)
        assert len(gradients)==309 and torch.equal(before,torch.get_rng_state())
        for n,p in base.named_parameters():torch.testing.assert_close(p.grad,gradients[n],rtol=1e-3,atol=2e-4)
        assert session.backend_calls>0 and session.compiled_outer_calls>0 and session.execution.graphs
    assert matching._outer is original


def test_silent_compiler_bypass_is_fatal_and_exception_restores_source(tmp_path):
    base=M.build_model(trim=False);V.activate(base);base.eval()
    xs,y=native_runtime.tensors(native_runtime.fixed_batch(2,3),torch.device('cpu'));original=matching._outer
    with pytest.raises(RuntimeError,match='bypassed'):
        with X.Session(tmp_path,backend='eager',cpu_test=True):base(*xs)
    assert matching._outer is original and X.CURRENT is None


def test_compilation_inside_measured_window_is_fatal(tmp_path):
    from tests.test_part_ev_relational_solver_execution import inputs
    with X.Session(tmp_path,backend='aot_eager',cpu_test=True) as s:
        s.execution.sweeps32(*inputs(3,torch.float32));s.phase='measured'
        with pytest.raises(Exception,match='Compiler invoked inside'):s.execution.sweeps32(*inputs(3,torch.float64))


def test_cache_is_bounded_and_symlinks_not_used(tmp_path,monkeypatch):
    p=tmp_path/'compiler_cache/kernel';p.parent.mkdir();p.write_bytes(b'123456789')
    monkeypatch.setitem(X.POLICY,'cache_bytes',8)
    with pytest.raises(OSError,match='512-MiB'):X.cache_bytes(tmp_path)


@pytest.mark.parametrize('phase,nodes,gpu,minutes',[
    ('prepare',1,False,120),('benchmark',2,True,150),('summary',1,False,15),('dispatch',1,False,30),
    ('train',2,True,28800),('complete',1,False,30),('evaluate',1,True,120),('report',1,False,60)])
def test_exact_resources_and_full_twenty_day_production(tmp_path,phase,nodes,gpu,minutes):
    l=launch(tmp_path);request=S.request(tmp_path,l,phase,plan=plan())
    assert '--partition=tigris' in request and f'--nodes={nodes}' in request and f'--ntasks={nodes}' in request
    assert '--ntasks-per-node=1' in request and '--time='+str(minutes) in request
    assert ('--gres=gpu:gh200:1' in request)==gpu
    assert '--cpus-per-task='+str(12 if gpu else 2 if phase in ('summary','dispatch','report') else 8) in request
    if phase=='train':assert '--signal=B:TERM@900' in request and '--no-requeue' in request
    if phase=='benchmark':
        from part_ev_relational_template import config as original
        assert C.POLICY['max_seconds']==8100 and C.POLICY['shutdown_margin']==900
        assert C.POLICY['max_seconds']+C.POLICY['shutdown_margin']==60*minutes
        assert original.MINUTES['benchmark']==330 and original.POLICY['max_seconds']==18000


def test_shortened_or_unadmitted_train_requests_are_rejected(tmp_path):
    l=launch(tmp_path)
    with pytest.raises(ValueError,match='Unadmitted'):S.request(tmp_path,l,'train')
    short=deepcopy(plan());short['recommendation']['train_allocations_minutes']=[27000]
    with pytest.raises(ValueError,match='twenty-day'):S.request(tmp_path,l,'train',plan=short)
    with pytest.raises(ValueError):S.request(tmp_path,l,'train_000',plan=plan())


def recommend_fixture(tmp_path,tau):
    from part_ev_relational_template_gh200.continuation import recommend
    return recommend(dict(training={'windows':[{'seconds':tau*100,'steps':100}]},stress={'seconds':tau*40,'measured_steps':40}),
        dict(seconds=10.,metric_seconds=1.),dict(restart_seconds=.2,weights_seconds=.1,weights_load_seconds=.1),
        10.,dict(train_seconds_per_batch=.001,val_seconds_per_batch=.001),10.,
        dict(processing_seconds=10.,write_seconds=.1,read_seconds=.1),launch(tmp_path),audit_seconds=2.)


def test_allocation_request_is_480h_while_measured_cost_remains_independent(tmp_path):
    row=recommend_fixture(tmp_path,1.16)
    assert row['train_allocations_minutes']==[28800] and row['measured_required_train_allocations_minutes'][0]<28800
    assert row['train_seconds']<480*3600 and row['continuation_attempt_boundaries']==[0,1000000]
    with pytest.raises(ValueError,match='infeasible'):recommend_fixture(tmp_path,2.)


def test_live_limit_is_never_silently_shortened(tmp_path,monkeypatch):
    monkeypatch.setattr(S,'command',lambda *a,**k:'State=UP MaxTime=19-00:00:00')
    with pytest.raises(ValueError,match='never shorten'):S.allocation_limit(launch(tmp_path))
    monkeypatch.setattr(S,'command',lambda *a,**k:'State=UP MaxTime=20-00:00:00')
    assert S.allocation_limit(launch(tmp_path))==480


def test_initial_pipeline_queues_dispatch_and_cannot_duplicate(tmp_path,monkeypatch):
    l=launch(tmp_path);seen=[]
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:None)
    monkeypatch.setattr(S,'preflight',lambda *a:seen.append(('preflight',a[2])))
    def command(args,**kw):seen.append(('submit',args));return str(100+len(seen))
    monkeypatch.setattr(S,'command',command)
    result=S.finish_pipeline(tmp_path,l)
    assert list(result['jobs'])==['prepare','benchmark','summary','dispatch'] and seen[0][0]=='preflight'
    submits=[row[1] for row in seen if row[0]=='submit']
    assert '--dependency=afterany:'+result['jobs']['benchmark'] in submits[2]
    assert '--dependency=afterok:'+result['jobs']['summary'] in submits[3]
    assert S.finish_pipeline(tmp_path,l)['status']=='already_queued' and len(seen)==5


def test_dispatch_authenticates_and_submits_exactly_one_chain(tmp_path,monkeypatch):
    l=launch(tmp_path);p=plan();seen=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:l)
    monkeypatch.setattr(P,'production_spec',lambda *a:seen.append('reconstruct') or p)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:seen.append('authenticate_dispatch'))
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:None)
    monkeypatch.setattr(S,'preflight',lambda *a:seen.append('preflight'))
    monkeypatch.setattr(S,'command',lambda args,**kw:seen.append(args) or str(300+len(seen)))
    row=S.dispatch(tmp_path)
    assert list(row['jobs'])==['train','complete','evaluate','report']
    assert seen[:3]==['authenticate_dispatch','reconstruct','preflight']
    request=next(v for v in seen if isinstance(v,list))
    assert '--time=28800' in request and '--nodes=2' in request
    count=sum(isinstance(v,list) for v in seen)
    assert S.dispatch(tmp_path)['status']=='already_submitted'
    assert sum(isinstance(v,list) for v in seen)==count==4


def test_missing_benchmark_or_failed_reconstruction_blocks_dispatch(tmp_path,monkeypatch):
    l=launch(tmp_path)
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:l)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:None)
    monkeypatch.setattr(S,'command',lambda *a,**k:pytest.fail('Failed admission reached sbatch'))
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,complete=True)))
    monkeypatch.setattr(P,'load',lambda *a,**k:{})
    with pytest.raises(FileNotFoundError):S.dispatch(tmp_path)
    assert not (tmp_path/'production_submissions.json').exists()


@pytest.mark.parametrize('reply',['unrecognized',None])
def test_unknown_submission_never_blindly_retries(tmp_path,monkeypatch,reply):
    l=launch(tmp_path);calls=[]
    def command(*a,**k):
        calls.append(1)
        if reply is None:raise subprocess.TimeoutExpired(a[0],10)
        return reply
    monkeypatch.setattr(S,'command',command)
    with pytest.raises((ValueError,subprocess.TimeoutExpired)):S.submit_one(tmp_path,l,'prepare',prefix='pipeline')
    with pytest.raises(ValueError,match='Unknown'):S.submit_one(tmp_path,l,'prepare',prefix='pipeline')
    assert calls==[1] and P.read(tmp_path/'pipeline_submissions.json')[0]['status']=='unknown'


def test_raw_incomplete_and_cpu_evidence_cannot_admit_training(tmp_path,monkeypatch):
    for raw in ({},dict(complete=True,content_hash='forged')):assert not E.summarize(raw,{},{} )['passed']
    checks={key:{} for key in E.CHECKS}
    with pytest.raises((ValueError,KeyError)):E.validate_checks(checks,{'model_inventories':{'candidate':[]}})
    assert {'compiler','compiled_profile'}<=E.CHECKS


def test_generated_shells_and_help_are_valid():
    root=Path(__file__).resolve().parents[1]
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path('/bin/bash')
    for kind in ('run','submit'):
        if bash.exists():
            result=subprocess.run([str(bash),'-n',str(root/f'sbatch/{kind}_part_ev_relational_template_gh200.sh')],capture_output=True,text=True)
            assert result.returncode==0,result.stderr
        result=subprocess.run([sys.executable,'-B','-S',str(root/f'scripts/{kind}_part_ev_relational_template_gh200.py'),'--help'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    text=(root/'sbatch/run_part_ev_relational_template_gh200.sh').read_text()
    assert '--standalone' not in text and '--nproc_per_node' not in text and 'srun --kill-on-bad-exit=1' in text
    assert 'export CUDA_VISIBLE_DEVICES=""' in text  # CPU stages only; allocated GPU IDs are preserved for GPU work.


def test_frozen_source_includes_all_compiler_dependencies_and_own_packages():
    root=Path(__file__).resolve().parents[1]
    assert 'part_ev_relational_template_gh200' in P.SOURCE_PACKAGES
    assert all(P.source_allowed('scripts/'+f) for f in P.DIAGNOSTIC_HELPERS)
    assert P.source_allowed('part_ev_relational_template_gh200/COPY_PROVENANCE.json')
    assert all((root/name).exists() for name in set(P.SOURCE_FILES)|S.REQUIRED_FILES)
    provenance=json.loads((root/'part_ev_relational_template_gh200/COPY_PROVENANCE.json').read_text())
    for name,digest in provenance['base_files_sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest


def test_substantive_completion_evaluation_and_transaction_rejections(tmp_path):
    from part_ev_relational_template_gh200.benchmark import software_probe
    row=software_probe(Context(),tmp_path)
    assert len(row['completion_rejections'])==6 and len(row['evaluation_rejections'])==3
    assert row['completion_idempotent'] and row['validation_selection_transaction']
    assert row['duplicate_rejected'] and row['unknown_no_retry']


@pytest.fixture(scope='module')
def learned(tmp_path_factory):
    ctx=Context();root=tmp_path_factory.mktemp('compiled_learning')
    with X.Session(root,backend='aot_eager',cpu_test=True) as session:
        ctx.execution=session
        base,model,opt,scaler,proof=V.learning(ctx,torch.device('cpu'),0,1)
    return ctx,base,model,opt,scaler,proof,root


def test_actual_cpu_learning_and_complete_populated_continuation(learned,tmp_path):
    ctx,base,model,opt,scaler,proof,root=learned
    assert proof['successful_updates']==16 and len(proof['active_parameters'])==309
    assert proof['final_loss_mean']<proof['initial_loss_mean']
    with X.Session(root,backend='aot_eager',cpu_test=True) as session:
        ctx.execution=session
        row=V.continuation(ctx,base,model,opt,scaler,proof,torch.device('cpu'),0,1,tmp_path)
    assert row['updates']==12 and len(row['trials'])==4 and all(r['exact_restore'] for r in row['trials'])


def test_rank_private_state_and_snapshot_aliases_are_checked():
    ctx=Context();base,_,opt,scaler=ctx.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
    state=ctx.engine.initial_state();auth={'fixture':'CPU not NCCL'}
    generators={k:torch.Generator().manual_seed(101).get_state() for k in ('train','val')}
    row=ctx.restart.snapshot(base,opt,scaler,state,auth,loader_generators=generators,world=1)
    state['exposure_train']['jets']=123;generators['train'].zero_()
    assert row['state']['exposure_train']['jets']==0 and row['rank_states'][0]['loader_generators']['train'].count_nonzero()
    both=deepcopy(row);both['world_size']=2;both['rank_states'].append(deepcopy(both['rank_states'][0]))
    assert ctx.restart.validate_payload(both,base,auth,world=2)
    for key in ('rng','modes','scaler','loader_generators','last_health'):
        changed=deepcopy(both);changed['rank_states'][1].pop(key)
        with pytest.raises(ValueError):ctx.restart.validate_payload(changed,base,auth,world=2)


def test_stop_replay_never_performs_model_updates():
    ctx=Context();seen=[]
    stream=iter(range(10));ctx.runtime.replay(stream,4,torch.device('cpu'),0,1)
    assert next(stream)==4
    ctx.runtime.STOP=True
    with pytest.raises(SystemExit) as stop:ctx.runtime.replay(stream,1,torch.device('cpu'),0,1)
    assert stop.value.code==75 and next(stream)==5


def test_cpu_completion_inspection_requires_one_cuda_generator_for_each_rank():
    # Synthetic serialized structure only; no CUDA state is applied or invented
    # as execution evidence. The byte count is an explicit fixture authority.
    ctx=Context();base,_,opt,scaler=ctx.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
    state=ctx.engine.initial_state();auth={'fixture':'private CUDA structure only'}
    row=ctx.restart.snapshot(base,opt,scaler,state,auth,loader_generators={},world=1)
    row['world_size']=2;row['rank_states'].append(deepcopy(row['rank_states'][0]))
    for part in row['rank_states']:
        part['rng']['cuda']=[torch.zeros(16,dtype=torch.uint8)]
        part['scaler']=dict(scale=65536.,growth_factor=2.,backoff_factor=.5,growth_interval=2000,_growth_tracker=0)
    assert ctx.restart.validate_payload(row,base,auth,world=2,cuda_bytes=16)
    for count in (0,2):
        broken=deepcopy(row);broken['rank_states'][1]['rng']['cuda']=[torch.zeros(16,dtype=torch.uint8)]*count
        with pytest.raises(ValueError,match='one visible'):ctx.restart.validate_payload(broken,base,auth,world=2,cuda_bytes=16)
