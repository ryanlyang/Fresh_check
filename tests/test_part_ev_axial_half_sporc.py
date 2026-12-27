"""Fresh half execution: actual CPU math/state; mocked scheduler authority."""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from part_ev_measurement_axial_half_sporc.context import context
from part_ev_measurement_axial_half_sporc import controller
from part_ev_measurement_axial_half_source import execution as X

ROOT=Path(__file__).resolve().parents[1]
PACKAGE='part_ev_measurement_axial_half_sporc'


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_independent_science_route_preserves_all_original_recipe_and_resource_gates():
    c=context();old=import_module('part_ev_measurement_axial_sporc.config')
    assert c.C.PACKAGE==PACKAGE and c.C.SOURCE_PACKAGE=='part_ev_measurement_axial_half_source'
    assert c.C.SCHEMA!=old.SCHEMA and c.C.science_hash()!=old.science_hash()
    for key in ('COUNTS','PLATFORM','POLICY','PARITY','MINUTES','AMP_GRADIENT_POLICY','RESTART_PROBE_POLICY'):
        assert getattr(c.C,key)==getattr(old,key)
    assert c.C.recipe()==old.recipe()
    assert c.C.MINUTES['benchmark']==360 and c.C.POLICY['max_seconds']==20700
    assert c.C.POLICY['measured']==4200 and c.C.POLICY['windows']==[1000,1000,1000,1000,200]
    assert c.C.POLICY['margin']==1.3 and c.C.POLICY['memory_fraction']==.9
    assert c.C.POLICY['single_training_allocation'] and not c.C.POLICY['allow_segmented']
    actual=c.C.SCIENCE['architecture'];baseline=old.SCIENCE['architecture']
    assert {k:v for k,v in actual.items() if k not in ('checkpoint','checkpoint_execution')}=={
        k:v for k,v in baseline.items() if k!='checkpoint'}
    assert actual['checkpoint']==X.VERSION and actual['checkpoint_execution']==X.DESCRIPTOR
    assert old.SCIENCE['architecture']['checkpoint']=='stage_and_query32_rng_preserved'


def test_stage_adapter_preserves_parameter_objects_names_buffers_rng_and_native_defaults():
    from part_ev_measurement_axial import model as original
    model=original.build_model(trim=False);before={n:p for n,p in model.named_parameters()}
    state=deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    X.half(model);X.require_half(model)
    assert len(before)==595 and sum(p.numel() for p in model.parameters())==2539618
    assert all(p is before[n] for n,p in model.named_parameters())
    assert all(torch.equal(v,model.state_dict()[n]) for n,v in state.items()) and torch.equal(rng,torch.get_rng_state())
    reference=X.eager_copy(model)
    assert [s.tile_checkpointed for s in reference.stages]==[False]*8
    assert [s.tile_checkpointed for s in model.stages]==list(X.MASK)
    old=original.build_model(trim=False)
    assert old.checkpointed and all(not hasattr(s,'tile_checkpointed') for s in old.stages)
    control=context().model.build_model('control',trim=False)
    assert not hasattr(control,'stages') and sum(p.numel() for p in control.parameters())==2327462


def test_all_595_gradients_dropout_bn_and_rng_match_native_nested_execution():
    c=context();old=import_module('part_ev_measurement_axial_sporc.context').context()
    raw=c.source('fixtures').batch(2,7,seed=1770)
    rng=torch.get_rng_state().clone();results=[]
    for owner in (old,c):
        model=owner.model.build_model(trim=False).train();xs=owner.source('verification').values(raw,torch.device('cpu'))
        torch.set_rng_state(rng)
        with owner.precision.audit_precision(model,expected_dtype=torch.float32) as precision:
            out=model(*xs)
            with owner.precision.backward_phase():out.square().sum().backward()
        results.append(dict(logits=out.detach(),gradients={n:p.grad for n,p in model.named_parameters()},
            state=dict(model.state_dict()),rng=torch.get_rng_state().clone(),precision=precision))
    a,b=results
    assert len(a['gradients'])==len(b['gradients'])==595
    c.source('packets').close(a['logits'],b['logits'],rtol=2e-5,atol=2e-6)
    for name,value in a['gradients'].items():c.source('packets').close(value,b['gradients'][name],rtol=2e-4,atol=2e-5)
    assert all(torch.equal(v,b['state'][n]) for n,v in a['state'].items())
    assert torch.equal(a['rng'],b['rng'])
    c.precision.validate(b['precision'],'torch.float32',inventory=c.precision.inventory(model),candidate=True,backward=True)


def test_source_execution_has_a_genuine_eager_reference_and_bound_raw_schedule(tmp_path):
    c=context();V=c.source('verification');Q=c.source('packets');E=c.source('evidence')
    model=c.model.build_model(trim=False)
    provisional=Q.save(tmp_path,'probes/numerical_state.pt',dict(state=V.weights(model),geometries={}),limit=128*2**20)
    row=V.execution(torch.device('cpu'),packet_root=tmp_path,shared_ref=provisional)
    spec=dict(initial_parameter_sha256={'candidate':c.runtime.parameter_digest(model)},
              linear_inventories={'candidate':sorted(c.precision.inventory(model))})
    E.validate_execution(row,spec,tmp_path,actual=False)
    raw=Q.load(tmp_path,row['packet'])
    assert raw['execution']['role_execution'][0]['tile_checkpoint_mask']==list(X.MASK)
    assert raw['execution']['role_execution'][1]['tile_checkpoint_mask']==[False]*8
    raw['execution']['role_execution'][1]['tile_checkpoint_mask']=list(X.MASK)
    changed=Q.save(tmp_path,'probes/changed.pt',raw,limit=128*2**20)
    with pytest.raises(ValueError,match='genuinely eager'):
        E.validate_execution(dict(row,packet=changed),spec,tmp_path,actual=False)


def test_independent_full_fp64_equations_eight_states_and_595_derivatives(tmp_path):
    c=context();proof=c.verification.math_checks(packet_root=tmp_path)
    c.port('evidence').validate_math(proof,packet_root=tmp_path)
    assert proof['gradient_tensors']==595 and len(proof['active'])==595


def test_half_profile_retains_every_original_scope_and_observes_real_tile_recomputation():
    c=context();proof=c.benchmark.profile(torch.device('cpu'),0,1)
    assert set(proof['stages'])==c.C.PROFILE_SCOPES
    assert proof['stages']['axial.recompute']['calls']==4
    assert all(v['calls']>0 for v in proof['stages'].values())


def test_complete_populated_disk_restore_and_live_mask_rejection(tmp_path):
    c=context();R=c.runtime;S=c.restart
    base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    xs,y=R.tensors(c.source('fixtures').batch(4,7),torch.device('cpu'))
    step=R.step(base,model,opt,scaler,xs,y,0,1,audit=True)
    state=c.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,exposure_train={'jets':4})
    private={k:torch.Generator().manual_seed(101).get_state() for k in ('train','val')};auth={'probe':'cpu_half'}
    row=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=1)
    path=tmp_path/'state.pt';torch.save(row,path);loaded=torch.load(path,weights_only=False)
    fresh,fresh_ddp,new_opt,new_scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    S.restore(loaded,fresh,new_opt,new_scaler,auth,rank=0,world=1,apply_rng=True)
    S.exact_loaded(loaded,fresh,new_opt,new_scaler,state,auth,private,1)
    assert row['rank_states'][0]['modes']['checkpoint_execution']==X.DESCRIPTOR and step['skipped']==0
    wrong=deepcopy(row);wrong['rank_states'][0]['modes'].pop('checkpoint_execution')
    with pytest.raises(ValueError,match='execution descriptor'):
        S.validate_payload(wrong,fresh,auth,world=1)
    fresh.stages[0].tile_checkpointed=False
    with pytest.raises(ValueError,match='half checkpoint'):
        S.validate_payload(row,fresh,auth,world=1)


@pytest.mark.parametrize('mode',['pipeline','dispatch','resume'])
def test_public_controller_rejects_production_modes_before_delegation(mode):
    with patch.object(controller.shared,'submit',side_effect=AssertionError('unrequested delegation')):
        with pytest.raises(SystemExit):controller.submit(['--mode',mode,'--reviewed','--output','unused'])


@pytest.mark.parametrize('phase',['train','evaluate','report','dispatch','resume'])
def test_worker_rejects_production_phases_before_delegation(phase):
    with patch.object(controller.shared,'worker',side_effect=AssertionError('unrequested delegation')):
        with pytest.raises(SystemExit):controller.worker(['--phase',phase,'--output','unused'])


def test_benchmark_chain_is_only_three_jobs_and_preserves_all_resources(tmp_path,monkeypatch):
    c=context();S=c.port('submission');P=c.protocol;out=tmp_path/'benchmark'
    launch=dict(content_hash='a'*64,output=str(out),python='/recorded/python',account='account',qos='qos',
                auto_production=False,single_training_allocation=True,allocation_limit_hours=480)
    calls=[]
    def command(argv,**kwargs):calls.append(argv);return str(12340+len(calls))
    monkeypatch.setattr(S,'command',command);monkeypatch.setattr(S,'preflight',lambda *a,**k:None)
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:None)
    result=S.finish_pipeline(out,launch)
    assert list(result['jobs'])==['prepare','benchmark','summary']
    assert '--time=360' in calls[1] and '--gres=gpu:a100:2' in calls[1]
    assert '--cpus-per-task=8' in calls[1] and '--mem=128G' in calls[1]
    assert '--signal=B:TERM@900' in calls[1]
    assert '--dependency=afterok:12341' in calls[1]
    assert '--dependency=afterany:12342' in calls[2]
    assert S.finish_pipeline(out,launch)['status']=='already_queued' and len(calls)==3
    assert not (out/'production_submissions.json').exists()


def test_unknown_scheduler_acknowledgement_blocks_blind_retry(tmp_path,monkeypatch):
    c=context();S=c.port('submission');P=c.protocol;out=tmp_path/'benchmark'
    launch=dict(content_hash='a'*64,output=str(out),python='/recorded/python',account='account',qos='qos',
                auto_production=False,single_training_allocation=True,allocation_limit_hours=480)
    calls=[]
    def command(argv,**kwargs):calls.append(argv);return 'unknown_ack'
    monkeypatch.setattr(S,'command',command)
    with pytest.raises(ValueError,match='acknowledgement'):S.submit_one(out,launch,'prepare',prefix='pipeline')
    assert P.read(out/'pipeline_submissions.json')[0]['status']=='unknown'
    with pytest.raises(ValueError,match='Unknown'):S.submit_one(out,launch,'prepare',prefix='pipeline')
    assert len(calls)==1


def test_plan_is_read_only_and_contains_the_half_descriptor_without_auto_production():
    target=ROOT/'checkpoints'/PACKAGE/'pytest_half_plan_must_not_exist'
    result=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/submit_part_ev_measurement_axial_half_sporc.py'),
        '--mode','plan','--output',str(target)],cwd=ROOT,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    row=json.loads(result.stdout)
    assert row['phase_minutes']['benchmark']==360 and row['resources']['gpus']==2
    assert row['full_candidate_trainings']==0 and row['automatic_production'] is False
    assert row['architecture']['architecture']['checkpoint_execution']==X.DESCRIPTOR
    assert not target.exists()


def test_source_closure_includes_exact_reviewed_adapter_and_all_new_entry_points():
    c=context();P=c.protocol;S=c.port('submission')
    required=set(P.SOURCE_FILES)|S.REQUIRED_FILES
    assert all((ROOT/name).is_file() for name in required)
    for name in ('part_ev_axial_memory/model.py','part_ev_axial_memory/policy.py',
                 'part_ev_measurement_axial_half_source/profiler.py',PACKAGE+'/binding.py',
                 'scripts/run_'+PACKAGE+'.py','sbatch/run_'+PACKAGE+'.sh'):
        assert P.source_allowed(name)
    assert not P.source_allowed('diagnostics/old/input.pt')


def test_configuration_is_torch_free_in_a_cold_process():
    result=subprocess.run([sys.executable,'-B','-c',
        "import sys;import part_ev_measurement_axial_half_sporc.config;assert 'torch' not in sys.modules"],
        cwd=ROOT,text=True,capture_output=True)
    assert result.returncode==0,result.stderr


def _half_distributed_worker(rank,uri,root):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(2)
    dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=180))
    try:
        c=context();R=c.runtime;S=c.restart;out=Path(root)
        norm=c.verification.normalization(c,torch.device('cpu'),rank,2,output=out)
        gradients=c.verification.gradients(c,torch.device('cpu'),rank,2,output=out)
        base,ddp,opt,scaler=R.fresh('candidate',torch.device('cpu'),2,trim=False)
        xs,y=R.tensors(c.source('fixtures').batch(4,3 if rank==0 else 7),torch.device('cpu'))
        step=R.step(base,ddp,opt,scaler,xs,y,0,2,audit=True)
        assert step['skipped']==0 and len(gradients['active'])==595
        state=c.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,exposure_train={'jets':8})
        private={k:torch.Generator().manual_seed(101+rank).get_state() for k in ('train','val')};auth={'probe':'two_rank_half'}
        R.seed_everything(101+rank)
        row=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=2)
        path=out/f'state_rank{rank}.pt';torch.save(row,path);loaded=torch.load(path,weights_only=False)
        fresh,new_ddp,new_opt,new_scaler=R.fresh('candidate',torch.device('cpu'),2,trim=False)
        S.restore(loaded,fresh,new_opt,new_scaler,auth,rank=rank,world=2,apply_rng=True)
        S.exact_loaded(loaded,fresh,new_opt,new_scaler,state,auth,private,2)
        # Continue from disk, then reject a genuine one-rank overflow jointly.
        resumed=R.step(fresh,new_ddp,new_opt,new_scaler,xs,y,1,2,audit=True)
        assert resumed['skipped']==0
        scaler=torch.amp.GradScaler('cpu',enabled=True)
        before=S.cpu_copy(new_opt.state_dict());weights=S.cpu_copy(dict(fresh.named_parameters()))
        overflow=R.step(fresh,new_ddp,new_opt,scaler,xs,y,2,2,inject_overflow=True)
        assert overflow['skipped']==1 and overflow['scale']==32768.
        S.compare(new_opt.state_dict(),before,exact=True)
        S.compare(S.cpu_copy(dict(fresh.named_parameters())),weights,exact=True)
        (out/f'rank{rank}.json').write_text(json.dumps(dict(normalization=norm,gradients=gradients,
            unequal_lengths=True,complete_disk_restart=True,resumed_update=True,joint_overflow=True)))
    finally:dist.destroy_process_group()


def test_actual_two_rank_ddp_normalization_gradients_disk_resume_and_joint_overflow(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_half_distributed_worker,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
    rows=[json.loads((tmp_path/f'rank{rank}.json').read_text()) for rank in (0,1)]
    c=context();model=c.model.build_model()
    c.port('evidence').validate_normalization([r['normalization'] for r in rows],tmp_path,actual=False)
    c.port('evidence').validate_gradients([r['gradients'] for r in rows],
        dict(model_inventories={'candidate':c.model.inventory(model)}),tmp_path)
    assert all(r['complete_disk_restart'] and r['resumed_update'] and r['joint_overflow'] for r in rows)


def test_committed_snapshot_is_independently_importable_and_rejects_source_tampering(tmp_path):
    import os
    import shutil
    c=context();P=c.protocol;S=c.port('submission');repo=tmp_path/'repo';repo.mkdir()
    paths=set(P.SOURCE_FILES)|S.REQUIRED_FILES
    for package in P.SOURCE_PACKAGES:
        paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/package).rglob('*')
                     if p.is_file() and P.source_allowed(p.relative_to(ROOT).as_posix()))
    for name in paths:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
    def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.STDOUT)
    git('init','-q');git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    git('add','.');git('commit','-qm','complete half source fixture')
    output=repo/'checkpoints'/PACKAGE/'run'
    proposal=dict(schema=c.C.SCHEMA,science_sha256=c.C.science_hash(),output=str(output),repo=str(repo),platform='sporc',
        resources=c.C.PLATFORM,policy=c.C.POLICY,tasks=[c.C.TASK],auto_production=False,max_train_hours=None,
        max_evaluate_hours=None,storage_policy='owned_remaining_plus_reserve_v1',python=sys.executable,
        allow_segmented=False,max_continuations=0,single_training_allocation=True,
        account='fixture',qos='fixture',qos_preflight=dict(account='fixture',qos='fixture'))
    launch=S.freeze(repo,output,proposal)
    assert P.verify_snapshot(output)==launch['source_sha256']
    code=('import importlib; from pathlib import Path; from '+PACKAGE+'.context import context; '
          'c=context(); P=c.protocol; P.verify_host=lambda r:None; '
          '[importlib.import_module(n[:-3].replace("/",".")) for n in c.port("submission").REQUIRED_FILES '
          'if n.startswith(c.package+"/")]; '
          '[c.source(n) for n in ("runtime","verification","evidence","audit_probe","restart_probe",'
          '"overflow_probe","stream_probe","continuation")]; '
          'P.load_launch(Path.cwd().parent,worker=True); '
          'm=c.model.build_model(); c.source("execution").require_half(m); '
          'assert sum(p.numel() for p in m.parameters())==2539618; '
          'assert c.source("verification").build_model.__module__=="part_ev_measurement_axial_half_source.model"')
    env=dict(os.environ,PYTHONPATH=str(output/'source'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2')
    result=subprocess.run([sys.executable,'-B','-c',code],cwd=output/'source',env=env,text=True,capture_output=True)
    assert result.returncode==0,result.stderr
    live=repo/PACKAGE/'config.py';live.write_text(live.read_text()+'\n# dirty fixture\n')
    with pytest.raises(ValueError,match='Commit/push/pull'):S.freeze(repo,output.parent/'next',proposal)
    assert P.verify_snapshot(output)==launch['source_sha256']
    frozen=output/'source'/PACKAGE/'config.py';frozen.write_text(frozen.read_text()+'\n# changed fixture\n')
    with pytest.raises(ValueError,match='Frozen source'):P.verify_snapshot(output)


def test_full_budget_keeps_live_single_allocation_rejection():
    c=context();recommend=c.port('continuation').recommend
    timing=dict(training=dict(windows=[dict(seconds=1.16656,steps=1)]),stress=dict(seconds=1.6231824,measured_steps=1))
    args=(timing,dict(seconds=142.0586,metric_seconds=1.1),
        dict(restart_seconds=27.5527,weights_seconds=.8059,weights_load_seconds=.116),800,
        dict(train_seconds_per_batch=.015636,val_seconds_per_batch=.1055),2,
        dict(processing_seconds=10,write_seconds=1,read_seconds=1),dict(allocation_limit_hours=480))
    with pytest.raises(ValueError,match='no clamping or automatic splitting'):recommend(*args,audit_seconds=270)
