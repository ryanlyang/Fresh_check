"""Local CPU/AOT and fake-Slurm software evidence; never actual A100 admission."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,os,subprocess,sys
import pytest
import torch
from part_ev_relational_compiled_sporc.context import Context
from part_ev_relational_compiled_sporc import config as C,protocol as P,submission as S,execution as X
from part_ev_relational_compiled_sporc import model as M,evidence as E,verification as V
from part_ev_relational_template import matching,runtime as native_runtime
from part_ev_relational_template.config import recipe as native_recipe
from scripts import submit_part_ev_relational_compiled_sporc as CLI
torch.set_num_threads(2)

def launch(output):
    return dict(schema=C.SCHEMA,science_sha256=C.science_hash(),repo=str(output.parents[2]),output=str(output),
        resources=C.PLATFORM,policy=C.POLICY,tasks=[C.TASK],python=sys.executable,account='fixture-account',
        platform='sporc',auto_production=True,max_train_hours=960,max_evaluate_hours=24,
        allocation_limit_hours=480,single_training_allocation=False,
        environment={'fixture':'not hardware'},storage_policy='owned_remaining_plus_reserve_v1',content_hash='a'*64)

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
    from part_ev_relational_compiled_sporc.precision import audit_precision,backward_phase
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

def test_substantive_completion_evaluation_and_transaction_rejections(tmp_path):
    from part_ev_relational_compiled_sporc.benchmark import software_probe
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

def test_cpu_completion_inspection_requires_two_cuda_generators_for_each_rank():
    # Synthetic serialized structure only; no CUDA state is applied or invented
    # as execution evidence. The byte count is an explicit fixture authority.
    ctx=Context();base,_,opt,scaler=ctx.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
    state=ctx.engine.initial_state();auth={'fixture':'private CUDA structure only'}
    row=ctx.restart.snapshot(base,opt,scaler,state,auth,loader_generators={},world=1)
    row['world_size']=2;row['rank_states'].append(deepcopy(row['rank_states'][0]))
    for part in row['rank_states']:
        part['rng']['cuda']=[torch.zeros(16,dtype=torch.uint8) for _ in range(2)]
        part['scaler']=dict(scale=65536.,growth_factor=2.,backoff_factor=.5,growth_interval=2000,_growth_tracker=0)
    assert ctx.restart.validate_payload(row,base,auth,world=2,cuda_bytes=16)
    for count in (0,1,3):
        broken=deepcopy(row);broken['rank_states'][1]['rng']['cuda']=[torch.zeros(16,dtype=torch.uint8)]*count
        with pytest.raises(ValueError,match='Both visible'):ctx.restart.validate_payload(broken,base,auth,world=2,cuda_bytes=16)
