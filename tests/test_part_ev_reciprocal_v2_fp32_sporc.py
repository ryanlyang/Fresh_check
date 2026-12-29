"""Fresh adopted precision: real CPU proofs/DDP, isolated source, mocked scheduler."""
from copy import deepcopy
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
import pytest
import torch
from part_ev_reciprocal_v2_fp32_sporc.context import context
from part_ev_reciprocal_v2_fp32_sporc import controller
from part_ev_reciprocal_v2_fp32_source import execution as X,policy as K

ROOT=Path(__file__).resolve().parents[1]
PACKAGE='part_ev_reciprocal_v2_fp32_sporc'
SOURCE='part_ev_reciprocal_v2_fp32_source'

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def test_fresh_authority_changes_only_precision_and_keeps_bounds_recipe_resources():
    c=context();old=import_module('part_ev_reciprocal_refinement_v2_sporc.config')
    assert c.C.SCHEMA!=old.SCHEMA and c.C.TASK!=old.TASK and c.C.science_hash()!=old.science_hash()
    for name in ('COUNTS','PARITY','PLATFORM','RESTART_PROBE_POLICY','GEOMETRY_POLICY','MASS_POLICY'):
        assert getattr(c.C,name)==getattr(old,name)
    assert c.C.recipe()==old.recipe()
    assert {k:v for k,v in c.C.POLICY.items() if k not in ('core_precision','max_seconds')}=={
        k:v for k,v in old.POLICY.items() if k!='max_seconds'}
    assert {k:v for k,v in c.C.MINUTES.items() if k!='benchmark'}=={k:v for k,v in old.MINUTES.items() if k!='benchmark'}
    actual=c.C.SCIENCE['architecture'];before=old.SCIENCE['architecture']
    assert {k:v for k,v in actual.items() if k not in ('precision','core_precision')}=={k:v for k,v in before.items() if k!='precision'}
    assert actual['core_precision']==K.CORE_PRECISION
    assert c.C.MINUTES['benchmark']==240 and c.C.POLICY['max_seconds']==13500
    assert c.C.POLICY['shutdown_margin']==900
    assert c.C.POLICY['measured']==4200 and c.C.POLICY['windows']==[1000,1000,1000,1000,200]
    assert c.C.POLICY['benchmark_bytes']==16*2**30 and c.C.POLICY['source_serial_proof_bytes']==2*2**30
    assert c.C.POLICY['memory_fraction']==.9 and c.C.POLICY['margin']==1.3
    assert c.C.POLICY['single_training_allocation'] and not c.C.POLICY['allow_segmented']
    assert c.C.AMP_GRADIENT_POLICY['fp16_probe_loss_scale']==256

def test_wrapper_preserves_exact_parameter_objects_initializer_rng_and_old_factories():
    from part_ev_reciprocal_refinement_v2 import model as original
    from part_ev_reciprocal_refinement.refinement import RefinementMacro
    m=original.build_model(trim=False);state=deepcopy(m.state_dict());objects=dict(m.named_parameters());rng=torch.get_rng_state().clone()
    X.adopt(m);X.require_core(m,checkpointed=True)
    assert len(objects)==147 and sum(p.numel() for p in m.parameters())==1238324
    assert all(p is objects[n] for n,p in m.named_parameters()) and torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(v,m.state_dict()[n]) for n,v in state.items())
    old=original.build_model(trim=False);assert all(type(x) is RefinementMacro for x in old.mod.macros)
    c=context();converted=c.model.build_model(trim=False)
    c.restart.compare(converted.state_dict(),state,exact=True)
    assert sum(isinstance(x,torch.nn.SyncBatchNorm) for x in converted.modules())==10
    control=c.model.build_model('control',trim=False)
    assert getattr(control,'refinement_arm')=='control' and sum(p.numel() for p in control.parameters())==2327462

@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_no_autocast_original_equations_all_147_gradients_and_input_graph_are_identical(dtype):
    c=context();old=import_module('part_ev_reciprocal_refinement_v2.model')
    V=c.source('verification');raw=c.source('fixtures').batch(2,7,seed=618);results=[]
    for build in (old.build_model,c.source('model').build_model):
        m=build(trim=False,checkpointed=False).to(dtype).eval();xs=V.values(raw,torch.device('cpu'),dtype);xs[1].requires_grad_()
        out=m(*xs);g=torch.autograd.grad(out.square().sum(),(*m.parameters(),xs[1]));results.append((out,g))
    assert torch.equal(results[0][0],results[1][0])
    assert all(torch.equal(a,b) for a,b in zip(results[0][1],results[1][1]))

@pytest.fixture(scope='module')
def precision_row():
    c=context();torch.set_num_threads(2);m=c.model.build_model(trim=False).train()
    xs=c.source('verification').values(c.source('fixtures').batch(2,7),torch.device('cpu'))
    with c.precision.audit_precision(m,expected_dtype=torch.float16) as row:
        with torch.autocast('cpu',dtype=torch.float16):out=m(*xs)
        (out.float().square().sum()*256).backward()
    return row,c.precision.inventory(m)

def test_actual_cpu_fp16_emulation_observes_fp32_forward_recompute_and_amp_elsewhere(precision_row):
    row,inventory=precision_row;c=context()
    c.precision.validate(row,'torch.float16',candidate=True,inventory=inventory,backward=True)
    assert row['passed'] and row['backward_boundary_thread'] is not None
    assert set(row['observed_activations'].values())=={'torch.float16'}
    for phase in ('forward','backward'):
        for name in c.source('precision').LEARNED:
            ops={k:v for k,v in row['functional'].items() if k.startswith(phase+':refinement.'+name+':')
                and any(op in k for op in ('aten.mm.','aten.addmm.','aten.bmm.'))}
            assert sum(ops.values())==6 and all(k.rsplit(':',1)[-1]=='torch.float32' for k in ops)

@pytest.mark.parametrize('change',['missing_policy','missing_module','outside_dtype','core_dtype','core_count','backward_count','missing_boundary','buckets'])
def test_precision_cannot_relax_boundary_or_missing_evidence(precision_row,change):
    row,inventory=precision_row;row=deepcopy(row)
    if change=='missing_policy':row.pop('core_precision')
    elif change=='missing_module':row['observed_activations'].pop(next(iter(row['observed_activations'])))
    elif change=='outside_dtype':row['observed_activations'][next(iter(row['observed_activations']))]='torch.float32'
    elif change=='missing_boundary':row['backward_boundary_thread']=None
    elif change=='buckets':row['gradient_buckets']=[1]
    else:
        phase='backward' if change=='backward_count' else 'forward'
        key=next(k for k in row['functional'] if k.startswith(phase+':refinement.projection:') and 'aten.mm.' in k)
        count=row['functional'].pop(key)
        row['functional'][key.replace('torch.float32','torch.float16') if change=='core_dtype' else key]=count if change=='core_dtype' else count-1
    with pytest.raises(ValueError):context().precision.validate(row,'torch.float16',candidate=True,inventory=inventory,backward=True)

def test_independent_fp64_whole_model_math_all_derivatives(tmp_path):
    c=context();row=c.verification.math_checks(packet_root=tmp_path)
    c.port('evidence').validate_math(row,packet_root=tmp_path)
    assert row['passed'] and len(row['active'])==147

@pytest.fixture(scope='module')
def numerical_pool(tmp_path_factory):
    c=context();torch.set_num_threads(2);root=tmp_path_factory.mktemp('fp32_reciprocal_pool')
    V=c.source('verification');Q=c.source('packets');E=c.source('evidence')
    from part_ev_native_geometry.policy import VERSION
    binding=dict(source_sha256='a'*64,science_sha256='b'*64,job_id='CPU_fixture',rank=0,
        world_size=2,gpu='CPU_TEST_NOT_A100',source_package=SOURCE)
    options=dict(geometry_policy=VERSION,geometry_binding=binding,geometry_execution='cpu')
    row=V.active(torch.device('cpu'),amp=True,packet_root=root,_cpu_amp_emulation=True,geometry_policy=VERSION,identity=binding)
    model=c.model.build_model(trim=False)
    spec=dict(model_inventories={'candidate':c.model.inventory(model)},
        initial_parameter_sha256={'candidate':c.runtime.parameter_digest(model)},linear_inventories={'candidate':c.precision.inventory(model)})
    return c,root,row,spec,options

def test_complete_three_role_pool_all_160_core_packets_and_checkpoint_eager_consumers(numerical_pool):
    c,root,row,spec,options=numerical_pool;E=c.source('evidence');V=c.source('verification')
    assert len(row['cases'])==3 and len(row['forward_cases'])==16
    assert row['force_bank']['case_count']==80 and row['force_bank']['packet_count']==160
    with pytest.raises(ValueError,match='Actual CUDA adopted core'):E.validate_active(row,spec,root,actual=False,**options)
    E.validate_active(row,spec,root,actual=False,_cpu_emulation=True,**options)
    execution=V.execution(torch.device('cpu'),packet_root=root,shared_ref=row['shared_state'])
    E.validate_execution(execution,spec,root,actual=False)
    row['shared_state']=execution['packet']
    assert c.protocol.used_bytes(root)<c.C.POLICY['source_serial_proof_bytes']//2
    raw=c.source('packets').load(root,execution['packet']);raw['execution']['role_execution'][1]['checkpointed']=[True]*3
    bad=c.source('packets').save(root,'probes/changed_execution.pt',raw,limit=128*2**20)
    with pytest.raises(ValueError,match='checkpoint/eager'):E.validate_execution(dict(execution,packet=bad),spec,root,actual=False)

@pytest.mark.parametrize('change',['missing','reorder','power','binding','forged_gradients'])
def test_core_bank_rejects_omissions_wrong_authority_and_agreeing_forged_roles(numerical_pool,change):
    c,root,row,spec,options=numerical_pool;F=c.source('force_bank');Q=c.source('packets');bank=deepcopy(row['force_bank'])
    if change=='missing':bank['cases'].pop()
    elif change=='reorder':bank['cases'].reverse()
    elif change=='power':bank['cases'][0]['power']=-19
    elif change=='binding':bank['binding']['rank']=1
    else:
        raw=Q.load(root,bank['cases'][0]['raw'])
        for value in raw['roles'].values():value['scaled_gradients'][5].add_(10.)
        bank['cases'][0]['raw']=Q.save(root,'probes/forged_core.pt',raw,limit=32*2**20)
    token=F.REQUIRE_CUDA.set(False)
    try:
        with F.binding(options['geometry_binding']),pytest.raises(ValueError):F.reconstruct(bank,root)
    finally:F.REQUIRE_CUDA.reset(token)

def test_original_full_model_fixed256_unscale_is_still_mandatory(numerical_pool):
    c,root,row,spec,options=numerical_pool;Q=c.source('packets');raw=Q.load(root,row['cases'][0])
    raw['fp16_probe']['scaled_input_gradient'].fill_(float('inf'))
    ref=Q.save(root,'probes/changed_scaled_input.pt',raw,limit=48*2**20)
    with pytest.raises(ValueError,match='finite|unscal|Scaled input-gradient'):
        c.source('evidence').validate_active(dict(row,cases=[ref,*row['cases'][1:]]),spec,root,actual=False,_cpu_emulation=True,**options)

def test_cpu_amp_cannot_impersonate_actual_cuda(tmp_path):
    V=context().source('verification')
    with pytest.raises(ValueError,match='Actual CUDA required'):V.active(torch.device('cpu'),amp=True,packet_root=tmp_path)

def test_populated_disk_state_exact_restore_and_live_precision_guard(tmp_path):
    c=context();R=c.runtime;S=c.restart;b,m,o,s=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    x,y=R.tensors(c.source('fixtures').batch(4,7),torch.device('cpu'));r=R.step(b,m,o,s,x,y,0,1,audit=True)
    state=c.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,exposure_train={'jets':4})
    private={k:torch.Generator().manual_seed(101).get_state() for k in ('train','val')};auth={'probe':'adopted_core_cpu'}
    row=S.snapshot(b,o,s,state,auth,loader_generators=private,world=1)
    path=tmp_path/'state.pt';torch.save(row,path);row=torch.load(path,weights_only=False)
    b,m,o,s=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    S.restore(row,b,o,s,auth,rank=0,world=1,apply_rng=True);S.exact_loaded(row,b,o,s,state,auth,private,1)
    assert r['skipped']==0 and row['rank_states'][0]['modes']['core_precision']==K.CORE_PRECISION
    wrong=deepcopy(row);wrong['rank_states'][0]['modes'].pop('core_precision')
    with pytest.raises(ValueError,match='precision'):S.validate_payload(wrong,b,auth,world=1)
    from part_ev_reciprocal_refinement.refinement import RefinementMacro
    b.mod.macros[0].__class__=RefinementMacro
    with pytest.raises(ValueError,match='execution'):S.validate_payload(row,b,auth,world=1)

def test_all_original_profile_scopes_survive_adoption():
    c=context();row=c.benchmark.profile(torch.device('cpu'),0,1)
    assert set(row['stages'])==c.C.PROFILE_SCOPES and all(r['calls']>0 for r in row['stages'].values())

@pytest.mark.parametrize('mode',['pipeline','dispatch','resume'])
def test_controller_blocks_unrequested_production_modes(mode):
    with patch.object(controller.shared,'submit',side_effect=AssertionError('unrequested scheduling')):
        with pytest.raises(SystemExit):controller.submit(['--mode',mode,'--output','unused'])

@pytest.mark.parametrize('phase',['train','complete','evaluate','report','dispatch','resume'])
def test_worker_blocks_unrequested_production_phases(phase):
    with patch.object(controller.shared,'worker',side_effect=AssertionError('unrequested worker')):
        with pytest.raises(SystemExit):controller.worker(['--phase',phase,'--output','unused'])

def test_three_job_chain_resources_dependencies_unknown_ack_and_duplicate_guard(tmp_path,monkeypatch):
    c=context();S=c.port('submission');P=c.protocol;out=tmp_path/'bench';calls=[]
    launch=dict(content_hash='a'*64,account='fixture',qos='fixture',python='/recorded/python',output=str(out),
        auto_production=False,single_training_allocation=True,allocation_limit_hours=480)
    def command(argv,**kwargs):calls.append(argv);return str(12340+len(calls))
    monkeypatch.setattr(S,'command',command);monkeypatch.setattr(S,'preflight',lambda *a,**k:None)
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:None)
    r=S.finish_pipeline(out,launch);assert list(r['jobs'])==['prepare','benchmark','summary']
    assert '--time=240' in calls[1] and '--gres=gpu:a100:2' in calls[1]
    assert '--cpus-per-task=8' in calls[1] and '--mem=128G' in calls[1] and '--signal=B:TERM@900' in calls[1]
    assert '--dependency=afterok:12341' in calls[1] and '--dependency=afterany:12342' in calls[2]
    assert S.finish_pipeline(out,launch)['status']=='already_queued' and len(calls)==3
    other=tmp_path/'unknown';monkeypatch.setattr(S,'command',lambda *a,**k:'unknown')
    with pytest.raises(ValueError,match='acknowledgement'):S.submit_one(other,launch,'prepare',prefix='pipeline')
    with pytest.raises(ValueError,match='Unknown'):S.submit_one(other,launch,'prepare',prefix='pipeline')

def test_complete_native_software_transactions_and_strong_v2_root_gates(tmp_path):
    c=context();r=c.port('benchmark').software_probe(c,tmp_path)
    assert r['passed'] and r['unknown_no_retry'] and r['duplicate_rejected']
    assert len(r['completion_rejections'])==6 and len(r['evaluation_rejections'])==3
    with pytest.raises(ValueError,match='Both actual ROOT restorations'):
        c.port('evidence').validate_root_v2([dict(rank=i,world_size=2) for i in (0,1)],{},tmp_path,{'cuda_rng_state_bytes':None})

def test_read_only_plan_and_cold_torch_free_config_and_bash_syntax():
    target=ROOT/'checkpoints'/PACKAGE/'pytest_plan_only'
    r=subprocess.run([sys.executable,'-B','scripts/submit_'+PACKAGE+'.py','--mode','plan','--output',str(target)],cwd=ROOT,text=True,capture_output=True)
    assert r.returncode==0,r.stderr
    row=json.loads(r.stdout)
    assert row['resources']['gpus']==2 and row['phase_minutes']['benchmark']==240 and row['automatic_production'] is False
    assert row['architecture']['architecture']['core_precision']==K.CORE_PRECISION and not target.exists()
    r=subprocess.run([sys.executable,'-B','-c',"import sys;import "+PACKAGE+".config;assert 'torch' not in sys.modules"],cwd=ROOT,text=True,capture_output=True)
    assert r.returncode==0,r.stderr
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else shutil.which('bash')
    for kind in ('run','submit'):
        shell=ROOT/'sbatch'/(kind+'_'+PACKAGE+'.sh');assert b'\r' not in shell.read_bytes()
        r=subprocess.run([bash,'-n',str(shell)],text=True,capture_output=True);assert r.returncode==0,r.stderr

def test_complete_committed_source_freeze_cold_worker_and_tampering_rejection(tmp_path):
    c=context();P=c.protocol;S=c.port('submission');repo=tmp_path/'repo';repo.mkdir()
    names=set(P.SOURCE_FILES)|S.REQUIRED_FILES
    for package in P.SOURCE_PACKAGES:
        names.update(p.relative_to(ROOT).as_posix() for p in (ROOT/package).rglob('*')
            if p.is_file() and P.source_allowed(p.relative_to(ROOT).as_posix()))
    for name in names:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
    def git(*args):return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.STDOUT)
    git('init','-q');git('config','user.name','Fixture');git('config','user.email','fixture@example.invalid')
    git('add','.');git('commit','-qm','complete adopted core source fixture')
    output=repo/'checkpoints'/PACKAGE/'run'
    proposal=dict(schema=c.C.SCHEMA,science_sha256=c.C.science_hash(),output=str(output),repo=str(repo),platform='sporc',
        resources=c.C.PLATFORM,policy=c.C.POLICY,tasks=[c.C.TASK],auto_production=False,max_train_hours=None,
        max_evaluate_hours=None,storage_policy='owned_remaining_plus_reserve_v1',python=sys.executable,
        allow_segmented=False,max_continuations=0,single_training_allocation=True,
        account='fixture',qos='fixture',qos_preflight=dict(account='fixture',qos='fixture'))
    launch=S.freeze(repo,output,proposal)
    assert P.verify_snapshot(output)==launch['source_sha256']
    code=('import sys,importlib,torch; from pathlib import Path; from '+PACKAGE+'.context import context; '
          'c=context(); P=c.protocol; P.verify_host=lambda r:None; P.load_launch(Path.cwd().parent,worker=True); '
          '[importlib.import_module(n[:-3].replace("/",".")) for n in c.port("submission").REQUIRED_FILES '
          'if n.startswith(c.package+"/")]; '
          '[c.source(n) for n in ("model","runtime","restart","precision","verification","force_bank","evidence",'
          '"controls","audit_probe","restart_probe","stream_probe","property_checks","transaction_checks")]; '
          'b,m,o,s=c.runtime.fresh("candidate",torch.device("cpu"),1,trim=False); '
          'c.source("execution").require_core(b,checkpointed=True); '
          'x,y=c.runtime.tensors(c.source("fixtures").batch(4,3),torch.device("cpu")); '
          'r=c.runtime.step(b,m,o,s,x,y,0,1,audit=True); assert r["precision"]["passed"]; '
          'assert len(list(b.parameters()))==147; '
          'C=c.source("force_bank").C; case=(7,4291,0.); '
          'a,audit=C.evaluate(case,torch.device("cpu"),scalar=False,audit=True); '
          'refs=[C.unscaled(C.evaluate(case,torch.device("cpu"),scalar=True,dtype=d)[0],0) '
          'for d in (torch.float32,torch.float64)]; '
          'packet=dict(case=list(case),power=0,roles={n:a for n in ("analytic_fp32","scalar_fp32")},'
          'precision={n:audit for n in ("analytic_fp32","scalar_fp32")}); '
          'assert C.all_passed(C.bank_checks(packet,*refs)); '
          'assert c.source("verification").W.run_role.__globals__["build_model"].__module__=="'+SOURCE+'.model"; '
          'assert not [n for n,m in tuple(sys.modules.items()) if n.split(".")[0] in P.SOURCE_PACKAGES '
          'and getattr(m,"__file__",None) and not Path(m.__file__).resolve().is_relative_to(Path.cwd())]')
    env=dict(os.environ,PYTHONPATH=str(output/'source'),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2')
    r=subprocess.run([sys.executable,'-B','-c',code],cwd=output/'source',env=env,text=True,capture_output=True,timeout=120)
    assert r.returncode==0,r.stdout+r.stderr
    live=repo/PACKAGE/'config.py';live.write_text(live.read_text()+'\n# dirty fixture\n')
    with pytest.raises(ValueError,match='Commit/push/pull'):S.freeze(repo,output.parent/'next',proposal)
    assert P.verify_snapshot(output)==launch['source_sha256']
    frozen=output/'source'/SOURCE/'model.py';frozen.write_text(frozen.read_text()+'\n# tampered fixture\n')
    with pytest.raises(ValueError,match='Frozen source'):P.verify_snapshot(output)

class BoundaryLoader:
    def __init__(self,c,split,batch,rank):
        self.generator=torch.Generator().manual_seed(1001+rank)
        self.raw=c.source('fixtures').batch(batch,3,seed=101+rank)
    def __iter__(self):
        torch.rand((),generator=self.generator);number=0
        while True:
            raw=deepcopy(self.raw);raw[0]['pf_features'][0,0,0]+=number*1e-4
            number+=1;yield raw

def _two_rank_worker(rank,uri,root):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(2);dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=240))
    try:
        c=context();R=c.runtime;V=c.verification;directory=Path(root);device=torch.device('cpu')
        normalization=V.normalization(c,device,rank,2,output=directory)
        gradients=V.gradients(c,device,rank,2,output=directory)
        b,m,o,s,learned=V.learning(c,device,rank,2,output=directory)
        continuation=V.continuation(c,b,m,o,s,learned,device,rank,2,directory/'probes/restart')
        c.model.close(b);del b,m,o,s
        # Run the actual strengthened v2 boundary body with explicitly synthetic
        # loaders. It must keep both independent restores and all three tails.
        B=c.port('benchmark');native=R.fresh
        def fresh(arm,device,world,**kwargs):
            b,m,o,_=native(arm,device,world,**kwargs)
            return b,m,o,torch.amp.GradScaler('cpu',enabled=True)
        def loader(split,inventory,batch,**kwargs):return BoundaryLoader(c,split,batch,kwargs.get('rank',0)),None
        model=c.model.build_model();spec=dict(model_inventories={'candidate':c.model.inventory(model)},inventory={})
        with patch.object(B,'build_loader',side_effect=loader),patch.object(B,'shutdown_loaders',return_value={}),patch.object(R,'fresh',side_effect=fresh):
            boundary=B.real_boundary(c,spec,directory/'boundary',device,rank,2)
        proofs=R.gather(boundary,2)
        c.port('evidence').validate_root_v2(proofs,spec,directory/'boundary',{'cuda_rng_state_bytes':None})
        (directory/f'rank{rank}.json').write_text(json.dumps(dict(normalization=normalization,gradients=gradients,
            learning=learned,continuation=continuation,boundary=boundary)))
    finally:dist.destroy_process_group()

def test_actual_two_rank_ddp_learning_all_gradients_seven_restarts_joint_overflow_and_two_boundaries(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_two_rank_worker,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
    c=context();rows=[json.loads((tmp_path/f'rank{i}.json').read_text()) for i in (0,1)]
    spec=dict(model_inventories={'candidate':c.model.inventory(c.model.build_model())})
    c.port('evidence').validate_gradients([r['gradients'] for r in rows],spec,tmp_path)
    c.port('evidence').validate_normalization([r['normalization'] for r in rows],tmp_path,actual=False)
    assert all(r['learning']['successful_updates']==16 and len(r['continuation']['trials'])==7
        and r['boundary']['restored_again'] and r['boundary']['exact_restores']==[False,True,True] for r in rows)

def test_scope_and_numeric_policy_mutation_is_rejected(monkeypatch):
    K.require_policy();before=context().C.science_hash()
    changed=deepcopy(context().C.AMP_GRADIENT_POLICY);changed['core_qualification_policy']['powers']=[-20]
    monkeypatch.setattr(context().C,'AMP_GRADIENT_POLICY',changed)
    assert context().C.science_hash()!=before
    monkeypatch.setitem(K.CORE_QUALIFICATION_POLICY['outer_gradient_bounds'],'rtol',.1)
    with pytest.raises(ValueError,match='policy changed'):K.require_policy()

def test_full_measured_allocation_rejection_remains_unchanged():
    c=context();D=c.port('continuation')
    args=(dict(training=dict(windows=[dict(seconds=3.,steps=1)]),stress=dict(seconds=2.,measured_steps=1)),
        dict(seconds=100.,metric_seconds=1.),dict(restart_seconds=10.,weights_seconds=.3,weights_load_seconds=.2),
        300.,dict(train_seconds_per_batch=.02,val_seconds_per_batch=.1),2.,
        dict(processing_seconds=20.,write_seconds=.2,read_seconds=.1),dict(allocation_limit_hours=480))
    with pytest.raises(ValueError,match='no clamping or automatic splitting'):D.recommend(*args,audit_seconds=200.)
