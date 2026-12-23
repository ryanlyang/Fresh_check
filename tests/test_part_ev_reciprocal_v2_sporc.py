"""Independent reciprocal v2 integration. Synthetic inputs; no remote submission."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
import pytest
import torch
from part_ev_reciprocal_refinement_v2_sporc.context import context
from part_ev_reciprocal_refinement_v2.policy import CORE_QUALIFICATION_POLICY

ROOT=Path(__file__).resolve().parents[1]


def test_independent_identity_exact_initializer_native_populations_and_recipe():
    from part_ev_reciprocal_refinement_sporc.context import context as old_context
    c=context();old=old_context();torch.set_num_threads(2)
    a=c.model.build_model(trim=False);b=old.model.build_model(trim=False)
    changed=[n for n,v in a.state_dict().items() if not torch.equal(v,b.state_dict()[n])]
    assert set(changed)=={f'mod.macros.{i}.t_raw' for i in range(3)}
    assert c.C.PACKAGE!=old.C.PACKAGE and c.C.TASK!=old.C.TASK and c.C.SCHEMA!=old.C.SCHEMA
    assert c.C.SCIENCE['architecture']['eta_init']==.0625 and old.C.SCIENCE['architecture']['eta_init']==.25
    assert c.C.recipe()==old.C.recipe() and c.C.PARITY==old.C.PARITY
    assert {k:v for k,v in c.C.POLICY.items() if k not in ('geometry_qualification','mass_qualification')}==old.C.POLICY
    assert c.C.MINUTES==old.C.MINUTES
    from part_ev_native_geometry.policy import VERSION,POLICY_SHA256
    assert c.C.GEOMETRY_POLICY==VERSION and old.C.GEOMETRY_POLICY is None
    assert c.C.POLICY['geometry_qualification']==dict(version=VERSION,policy_sha256=POLICY_SHA256)
    assert c.C.AMP_GRADIENT_POLICY['core_qualification_policy']==CORE_QUALIFICATION_POLICY
    assert 'core_qualification_policy' not in old.C.AMP_GRADIENT_POLICY
    assert c.C.science_hash()!=old.C.science_hash()
    assert sum(p.numel() for p in a.parameters())==1238324 and len(list(a.parameters()))==147
    assert len(a.mod.blocks)==2 and len(a.mod.macros)==3 and len(a.mod.cls_blocks)==2
    from part_ev_transformer_sporc.normalization import DistributedBatchNorm1d
    assert sum(isinstance(m,DistributedBatchNorm1d) for m in a.modules())==10
    native=c.source('model').build_model(trim=False)
    c.restart.compare(a.state_dict(),native.state_dict(),exact=True)
    assert c.source('observations').collect is old.source('observations').collect
    deployment=c.model.deployment()
    assert deployment['qualification_policy']==CORE_QUALIFICATION_POLICY['version']
    assert 'readiness' not in deployment


def test_policy_hash_and_frozen_dependencies_are_complete(monkeypatch):
    c=context();P=c.protocol;S=c.port('submission')
    names={p.relative_to(ROOT).as_posix() for package in P.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}|set(P.SOURCE_FILES)
    assert S.REQUIRED_FILES<=names
    assert all((ROOT/n).is_file() and P.source_allowed(n) for n in names)
    assert 'part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md' in names
    before=c.C.science_hash();changed=copy.deepcopy(c.C.AMP_GRADIENT_POLICY)
    changed['core_qualification_policy']['loss_scale']=1.
    monkeypatch.setattr(c.C,'AMP_GRADIENT_POLICY',changed)
    assert c.C.science_hash()!=before


def test_freezer_rejects_missing_new_dynamic_dependencies_before_output(tmp_path,monkeypatch):
    c=context();P=c.protocol;S=c.port('submission')
    names={p.relative_to(ROOT).as_posix() for package in P.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}|set(P.SOURCE_FILES)
    monkeypatch.setattr(S,'dirty_relevant',lambda _:[])
    monkeypatch.setattr(S,'command',lambda *a,**k:'a'*40)
    output=tmp_path/'checkpoints'/c.C.PACKAGE/'must_not_exist'
    for module in ('streams','core_checks','quality','benchmark'):
        missing='part_ev_reciprocal_refinement_v2_source/'+module+'.py'
        tree='\0'.join(sorted(names-{missing})).encode()+b'\0'
        monkeypatch.setattr(S.subprocess,'check_output',lambda *a,**k:tree)
        with pytest.raises(ValueError,match='source is not committed'):S.freeze(tmp_path,output,{})
        assert not output.exists()


def test_v2_binder_rejects_foreign_namespace_and_template():
    from part_ev_reciprocal_refinement_v2_sporc.binding import bind
    for name,template in [('part_ev_reciprocal_refinement.model','runtime'),
        ('part_ev_reciprocal_refinement_v2_sporc.runtime','../engine'),
        ('part_ev_reciprocal_refinement_v2_source.model','model')]:
        with pytest.raises(ValueError):bind(name,template,{})


def test_native_math_and_all_parameter_input_derivatives(tmp_path):
    c=context();torch.set_num_threads(2)
    row=c.verification.math_checks(packet_root=tmp_path)
    c.port('evidence').validate_math(row,packet_root=tmp_path)
    assert row['passed'] and len(row['active'])==147


def test_real_three_role_source_pool_adopted_core_and_checkpoint_consumers(tmp_path):
    c=context();torch.set_num_threads(2);V=c.source('verification');E=c.source('evidence');Q=c.source('packets')
    from part_ev_native_geometry.policy import VERSION
    binding=dict(source_sha256='a'*64,science_sha256='b'*64,job_id='CPU_fixture',rank=0,
        world_size=2,gpu='CPU_TEST_NOT_A100',source_package=c.C.SOURCE_PACKAGE)
    options=dict(geometry_policy=VERSION,geometry_binding=binding,geometry_execution='cpu')
    row=V.active(torch.device('cpu'),amp=True,packet_root=tmp_path,_cpu_amp_emulation=True,
        geometry_policy=VERSION,identity=binding)
    model=c.model.build_model(trim=False)
    spec=dict(model_inventories={'candidate':c.model.inventory(model)},
        initial_parameter_sha256={'candidate':c.runtime.parameter_digest(model)},
        linear_inventories={'candidate':c.precision.inventory(model)})
    assert len(row['cases'])==3 and len(row['forward_cases'])==16 and row['force_bank']['case_count']==80
    # CPU emulation is explicitly rejected on the production reconstruction path.
    with pytest.raises(ValueError,match='Actual CUDA adopted core'):E.validate_active(row,spec,tmp_path,actual=False,**options)
    E.validate_active(row,spec,tmp_path,actual=False,_cpu_emulation=True,**options)
    execution=V.execution(torch.device('cpu'),packet_root=tmp_path,shared_ref=row['shared_state'])
    E.validate_execution(execution,spec,tmp_path,actual=False)
    row['shared_state']=execution['packet']
    raw=Q.load(tmp_path,row['cases'][0]);bad=copy.deepcopy(raw)
    bad['fp16_probe']['scaled_input_gradient'].fill_(float('inf'))
    ref=Q.save(tmp_path,'probes/gradients/tampered_scaled_input.pt',bad,limit=48*2**20)
    changed=dict(row,cases=[ref,*row['cases'][1:]])
    with pytest.raises(ValueError,match='unscal|finite|Scaled input-gradient mismatch'):
        E.validate_active(changed,spec,tmp_path,actual=False,_cpu_emulation=True,**options)
    bad_bank=copy.deepcopy(row);bad_bank['force_bank']['cases'].pop()
    with pytest.raises(ValueError,match='Every ordered original core case'):
        E.validate_active(bad_bank,spec,tmp_path,actual=False,_cpu_emulation=True,**options)
    assert c.protocol.used_bytes(tmp_path)<c.C.POLICY['source_serial_proof_bytes']//2


def test_cpu_emulation_cannot_be_queued_as_actual_amp(tmp_path):
    c=context();V=c.source('verification')
    with pytest.raises(ValueError,match='Actual CUDA required'):V.active(torch.device('cpu'),amp=True,packet_root=tmp_path)
    with pytest.raises(ValueError):V.active(torch.device('cpu'),amp=False,packet_root=tmp_path,_cpu_amp_emulation=True)


def test_uncapped_full_production_walltime_and_initial_request(tmp_path):
    c=context();S=c.port('submission');D=c.port('continuation')
    launch=dict(account='fixture',qos='fixture',python='/existing/python',single_training_allocation=True)
    request=S.request(tmp_path,launch,'benchmark')
    assert '--time=135' in request and '--gres=gpu:a100:2' in request
    timing={'training':{'windows':[{'seconds':800.,'steps':1000}]},'stress':{'seconds':28.,'measured_steps':40}}
    v={'seconds':50.,'metric_seconds':2.};io={'restart_seconds':1.,'weights_seconds':.3,'weights_load_seconds':.2}
    replay={'train_seconds_per_batch':.1,'val_seconds_per_batch':.1}
    finite={'processing_seconds':20.,'write_seconds':.2,'read_seconds':.1}
    rec=D.recommend(timing,v,io,5.,replay,3.,finite,launch,audit_seconds=10.)
    assert rec['train_allocations_minutes'][0]>5*24*60 and rec['margin']==1.3
    plan={'authorizes_training':True,'tasks':[c.C.TASK],'recommendation':rec}
    assert '--time='+str(rec['train_allocations_minutes'][0]) in S.request(tmp_path,launch,'train',plan=plan)
    with pytest.raises(ValueError,match='live limit'):
        D.recommend(timing,v,io,5.,replay,3.,finite,dict(launch,allocation_limit_hours=120),audit_seconds=10.)
    with pytest.raises(ValueError):S.request(tmp_path,launch,'train_001',plan=plan)
    with pytest.raises(ValueError):S.request(tmp_path,launch,'train')


def test_transactions_completion_evaluation_and_submission_software(tmp_path):
    c=context();result=c.port('benchmark').software_probe(c,tmp_path)
    assert result['passed'] and result['unknown_no_retry'] and result['duplicate_rejected']
    assert result['initial_phases']==['prepare','benchmark','summary','dispatch']
    assert len(result['completion_rejections'])==6 and len(result['evaluation_rejections'])==3
    with pytest.raises(ValueError):c.engine.verify_history(tmp_path,c.engine.initial_state(),{},complete=True)


def fake_launch(root):
    return dict(content_hash='1'*64,account='fixture',qos='fixture',python='/fixture/not_executed',
        output=str(root),auto_production=True,single_training_allocation=True,allocation_limit_hours=None)


def fake_plan(c):
    return c.protocol.hashed(dict(authorizes_training=True,tasks=[c.C.TASK],recommendation=dict(
        segments=1,train_allocations_minutes=[20000],continuation_attempt_boundaries=[0,1000000],
        shutdown_margin_seconds=900,evaluate_minutes=600)))


def test_initial_dispatch_automatic_single_chain_and_independent_admission(tmp_path,monkeypatch):
    c=context();P=c.protocol;S=c.port('submission');launch=fake_launch(tmp_path);plan=fake_plan(c)
    calls=[];audits=[]
    def command(argv,**kwargs):calls.append(argv);return str(500+len(calls))
    monkeypatch.setattr(S,'command',command);monkeypatch.setattr(S,'preflight',lambda *a,**k:None)
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:{})
    first=S.finish_pipeline(tmp_path,launch)
    assert list(first['jobs'])==['prepare','benchmark','summary','dispatch']
    assert '--dependency=afterok:503' in calls[3]
    assert S.finish_pipeline(tmp_path,launch)['status']=='already_queued' and len(calls)==4
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:launch)
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a,**k:None)
    def admitted(_):audits.append(True);return plan
    monkeypatch.setattr(P,'production_spec',admitted)
    result=S.dispatch(tmp_path)
    assert list(result['jobs'])==['train','complete','evaluate','report'] and len(calls)==8
    assert '--time=20000' in calls[4]
    assert S.dispatch(tmp_path)['status']=='already_submitted' and len(calls)==8 and len(audits)==2
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,authorizes_training=True)))
    def failed(_):raise ValueError('missing raw v2 proof')
    monkeypatch.setattr(P,'production_spec',failed)
    with pytest.raises(ValueError,match='raw v2 proof'):S.dispatch(tmp_path)
    assert len(calls)==8


def test_unknown_partial_production_never_creates_second_training_root(tmp_path,monkeypatch):
    c=context();P=c.protocol;S=c.port('submission');launch=fake_launch(tmp_path);calls=[]
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:launch)
    monkeypatch.setattr(P,'production_spec',lambda _:fake_plan(c))
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:{})
    monkeypatch.setattr(S,'authenticate_dispatch',lambda *a,**k:None)
    monkeypatch.setattr(S,'preflight',lambda *a,**k:None)
    def command(argv,**kwargs):calls.append(argv);return '999' if len(calls)==1 else 'unknown acknowledgement'
    monkeypatch.setattr(S,'command',command)
    with pytest.raises(ValueError):S.dispatch(tmp_path)
    assert len(calls)==2
    for _ in range(2):
        with pytest.raises(ValueError,match='Unknown/ambiguous'):S.dispatch(tmp_path)
    assert len(calls)==2


class SyntheticLoader:
    """Native-shaped deterministic fixture stream; never labelled real ROOT evidence."""
    def __init__(self,c,split,batch,rank):
        self.c=c;self.batch=batch;self.index=0;self.seed=101+rank+(100 if split=='val' else 0)
        self.generator=torch.Generator().manual_seed(self.seed)
    def __iter__(self):return self
    def __next__(self):
        value=self.c.source('fixtures').batch(self.batch,3,seed=self.seed+self.index)
        self.index+=1;return value


def test_real_root_probe_control_flow_two_restores_and_attempt_skip_bookkeeping(tmp_path,monkeypatch):
    c=context();B=c.port('benchmark');R=c.runtime;P=c.protocol;S=c.restart
    torch.set_num_threads(2);R.STOP=False;R.DEADLINE=float('inf')
    native_fresh=R.fresh;native_step=R.step
    def fresh(arm,device,world,**kw):
        b,m,o,_=native_fresh(arm,device,world,**kw)
        return b,m,o,torch.amp.GradScaler('cpu',enabled=True)
    def step(b,m,o,sc,x,y,index,world,**kw):
        return native_step(b,m,o,sc,x,y,index,world,inject_overflow=index==0,**kw)
    monkeypatch.setattr(R,'fresh',fresh);monkeypatch.setattr(R,'step',step)
    def loader(split,inventory,batch,**kw):return SyntheticLoader(c,split,batch,kw.get('rank',0)),None
    monkeypatch.setattr(B,'build_loader',loader)
    monkeypatch.setattr(B,'shutdown_loaders',lambda *a,**k:{'synthetic_cleanup':True})
    proof=B.real_boundary(c,{'inventory':{}},tmp_path,torch.device('cpu'),0,1)
    assert proof['world_size']==1 and proof['restored_again'] and len(proof['loader_shutdown'])==3
    raw=c.port('proofs').load(tmp_path,proof['transcript'])
    assert len(raw['prefix'])==4 and sum(r['skipped'] for r in raw['prefix'])==1
    assert len(raw['trials'])==3 and all(len(t['rows'])==3 for t in raw['trials'])
    states=[c.port('proofs').load(tmp_path,ref) for ref in raw['states']]
    assert all(s['state']['step']==7 and s['state']['successful_updates']==6 and s['state']['amp_skipped_steps']==1 for s in states)
    assert all(s['shared']['optimizer']['step_counter']==0 for s in states)
    S.compare(states[1],states[0]);S.compare(states[2],states[0])
    with pytest.raises(ValueError):c.port('evidence').validate_root_v2([proof,proof],{},tmp_path,{'cuda_rng_state_bytes':1})
    # Exercise the logical two-record reconstruction with explicitly simulated
    # CPU rank envelopes. This does not test communication or CUDA identity.
    Q=c.port('proofs');mapping={}
    for i,old_ref in enumerate([proof['initial_state'],*raw['states']]):
        payload=copy.deepcopy(Q.load(tmp_path,old_ref));payload['world_size']=2
        payload['rank_states']=[copy.deepcopy(payload['rank_states'][0]) for _ in range(2)]
        mapping[old_ref['file']]=Q.save(tmp_path,f'probes/distributed/cpu_rank_envelope_{i}.pt',payload)
    transcript=copy.deepcopy(raw)
    transcript['initial_state']=mapping[proof['initial_state']['file']]
    transcript['states']=[mapping[r['file']] for r in raw['states']]
    tr=Q.save(tmp_path,'probes/distributed/cpu_rank_transcript.pt',transcript)
    simulated=[]
    for rank in (0,1):
        p=dict(proof,rank=rank,world_size=2,transcript=tr)
        for name in ('initial_state','reference_state','actual_state','repeat_state'):p[name]=mapping[proof[name]['file']]
        simulated.append(p)
    model=c.model.build_model(trim=False)
    spec={'model_inventories':{'candidate':c.model.inventory(model)}}
    c.port('evidence').validate_root_v2(simulated,spec,tmp_path,{'cuda_rng_state_bytes':None})
    broken=copy.deepcopy(transcript);broken['trials'][-1]['rows'][0].pop('gradient_norm')
    bad=Q.save(tmp_path,'probes/distributed/missing_gradient_norm.pt',broken)
    with pytest.raises((ValueError,KeyError)):
        c.port('evidence').validate_root_v2([dict(p,transcript=bad) for p in simulated],spec,tmp_path,{'cuda_rng_state_bytes':None})
    broken=copy.deepcopy(transcript);broken['trials'].pop()
    bad=Q.save(tmp_path,'probes/distributed/missing_second_restoration.pt',broken)
    with pytest.raises(ValueError,match='trial identity'):
        c.port('evidence').validate_root_v2([dict(p,transcript=bad) for p in simulated],spec,tmp_path,{'cuda_rng_state_bytes':None})


def test_serial_learning_and_twelve_success_ranger_lookahead_scaler_rng_tails(tmp_path):
    """Real full candidate/optimizer on CPU; this cannot certify distributed CUDA."""
    c=context();R=c.runtime;S=c.restart;torch.set_num_threads(2)
    R.STOP=False;R.DEADLINE=float('inf')
    base,model,opt,scaler,learned=c.verification.learning(c,torch.device('cpu'),0,1,output=tmp_path)
    assert learned['successful_updates']==16 and learned['final_loss_mean']<=.99*learned['initial_loss_mean']
    Q=c.port('proofs');origin=Q.load(tmp_path,learned['state']);auth={'probe':'distributed_learning'}
    references={};private=origin['rank_states'][0]['loader_generators']
    for trial in ('uninterrupted','restored','restored_again','overflow','overflow_restored','overflow_restored_again'):
        if trial=='uninterrupted':state=copy.deepcopy(origin['state'])
        else:
            base,model,opt,_=R.fresh('candidate',torch.device('cpu'),1,trim=False)
            scaler=torch.amp.GradScaler('cpu',enabled=True)
            state=S.restore(origin,base,opt,scaler,auth,rank=0,world=1,apply_rng=True)
            S.exact_loaded(origin,base,opt,scaler,state,auth,private,1)
        successes=0;records=[];family='overflow' if trial.startswith('overflow') else 'ordinary'
        for attempt in range(64):
            if successes in (3,7) and 'restored' in trial:
                mid=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=1)
                base,model,opt,_=R.fresh('candidate',torch.device('cpu'),1,trim=False)
                scaler=torch.amp.GradScaler('cpu',enabled=True)
                state=S.restore(mid,base,opt,scaler,auth,rank=0,world=1,apply_rng=True)
                S.exact_loaded(mid,base,opt,scaler,state,auth,private,1)
            xs,y=R.tensors(c.source('fixtures').batch(10,7+successes%3,seed=618+successes),torch.device('cpu'))
            row=R.step(base,model,opt,scaler,xs,y,state['step'],1,audit=attempt==0,
                inject_overflow=family=='overflow' and attempt==0)
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped']
            state['successful_updates']+=1-row['skipped'];state['exposure_train']['jets']+=row['exposure_counts']['jets']
            successes+=1-row['skipped']
            payload=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=1)
            S.validate_payload(payload,base,auth,world=1)
            if family in references:
                other,scalar=references[family][attempt];S.compare(payload,other)
                assert all(row[k]==scalar[k] for k in ('skipped','scale','growth_tracker','lookahead','learning_rate'))
                assert abs(row['loss']-scalar['loss'])<=min(2e-4,1e-4+1e-5*abs(scalar['loss']))
            records.append((payload,{k:row[k] for k in ('loss','skipped','scale','growth_tracker','lookahead','learning_rate')}))
            if successes==12:break
        assert successes==12 and state['successful_updates']==28 and opt.step_counter==4
        assert len(records)==(13 if family=='overflow' else 12)
        references.setdefault(family,records)
        c.model.close(base)


def test_complete_frozen_dependency_closure_without_checkout_imports(tmp_path):
    c=context();P=c.protocol;source=tmp_path/'source'
    names={p.relative_to(ROOT).as_posix() for package in P.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}|set(P.SOURCE_FILES)
    for name in names:
        assert P.source_allowed(name) and (ROOT/name).is_file()
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    program="""import importlib,sys,torch
from pathlib import Path
from part_ev_reciprocal_refinement_v2_sporc.context import context
c=context();torch.set_num_threads(2)
b,m,o,s=c.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
x,y=c.runtime.tensors(c.source('fixtures').batch(4,3),torch.device('cpu'))
r=c.runtime.step(b,m,o,s,x,y,0,1,audit=True)
assert r['precision']['passed'] and len(list(b.parameters()))==147
for name in ('protocol','submission','engine','benchmark','evidence','restart','retention','status','verification'):c.port(name)
for name in ('benchmark','controls','verification','force_bank','evidence'):c.source(name)
root=Path.cwd().resolve()
escaped=[n for n,m in tuple(sys.modules.items()) if n.startswith(('part_ev_','part_layerwise_')) and getattr(m,'__file__',None) and not Path(m.__file__).resolve().is_relative_to(root)]
assert not escaped,escaped
assert c.C.SCIENCE['architecture']['eta_init']==.0625
print('isolated v2 source closure passed')
"""
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,'-B','-c',program],cwd=source,env=env,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr


def test_read_only_plan_and_shell_wrappers():
    package=context().C.PACKAGE
    result=subprocess.run([sys.executable,'-B',str(ROOT/'scripts'/('submit_'+package+'.py')),
        '--mode','plan','--output',str(ROOT/'checkpoints'/package/'local_readonly_plan')],
        cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    row=json.loads(result.stdout)
    assert row['phase_minutes']['benchmark']==135 and row['recipe']['global_batch_size']==512
    assert row['resources']['gpus']==2 and row['extra_full_controls']==0
    assert not (ROOT/'checkpoints'/package/'local_readonly_plan').exists()
    bash=shutil.which('bash') if os.name!='nt' else 'C:/Program Files/Git/bin/bash.exe'
    for name in ('submit','run'):
        check=subprocess.run([bash,'-n',str(ROOT/'sbatch'/(name+'_'+package+'.sh'))],capture_output=True,text=True)
        assert check.returncode==0,check.stderr


class InfiniteFixture(torch.utils.data.IterableDataset):
    def __iter__(self):
        info=torch.utils.data.get_worker_info();i=0
        while True:
            yield torch.tensor([info.id,i]);i+=1


@pytest.mark.parametrize('workers',[1,2])
def test_real_private_loader_workers_retire_cooperatively(workers):
    c=context();L=c.port('loaders')
    loader=torch.utils.data.DataLoader(InfiniteFixture(),batch_size=4,num_workers=workers,
        persistent_workers=True,multiprocessing_context='spawn',generator=torch.Generator().manual_seed(101))
    loader=L.cooperative_loader(loader);iterator=iter(loader)
    assert next(iterator).shape==(4,2)
    proof=L.shutdown_loader(loader)
    c.port('loader_evidence').validate_shutdown(proof,workers,cuda=False)


def _two_rank_worker(rank,uri,root):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(2);dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=240))
    try:
        c=context();R=c.runtime;directory=Path(root);V=c.verification
        normalization=V.normalization(c,torch.device('cpu'),rank,2,output=directory)
        gradients=V.gradients(c,torch.device('cpu'),rank,2,output=directory)
        b,m,o,s,learned=V.learning(c,torch.device('cpu'),rank,2,output=directory)
        continuation=V.continuation(c,b,m,o,s,learned,torch.device('cpu'),rank,2,directory/'probes/restart')
        (directory/f'rank{rank}.json').write_text(json.dumps(dict(normalization=normalization,gradients=gradients,learning=learned,continuation=continuation)))
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Installed local CPU PyTorch has no Gloo; real two-rank execution remains pending')
def test_actual_two_rank_gradients_learning_and_complete_repeated_restart(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_two_rank_worker,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
    c=context();rows=[json.loads((tmp_path/f'rank{r}.json').read_text()) for r in (0,1)]
    spec={'model_inventories':{'candidate':c.model.inventory(c.model.build_model())}}
    c.port('evidence').validate_gradients([r['gradients'] for r in rows],spec,tmp_path)
    c.port('evidence').validate_normalization([r['normalization'] for r in rows],tmp_path,actual=False)
    assert all(len(r['continuation']['trials'])==7 for r in rows)


class EngineFixtureLoader:
    def __init__(self,c,split,batch,rank):
        self.generator=torch.Generator().manual_seed(1001+rank)
        self.raw=c.source('fixtures').batch(batch,3,seed=101+rank)
    def __iter__(self):
        torch.rand((),generator=self.generator);number=0
        while True:
            row=copy.deepcopy(self.raw);row[0]['pf_features'][0,0,0]+=number*1e-4
            number+=1;yield row


def _two_rank_engine_worker(rank,uri,root):
    from datetime import timedelta
    import torch.distributed as dist
    from part_ev_fullscale.data import CLASSES
    torch.set_num_threads(2);dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=240))
    try:
        c=context();R=c.runtime;S=c.restart;P=c.protocol;E=c.engine;module=c.port('engine');directory=Path(root)
        def metadata():
            inv={'splits':{}}
            for split in ('train','val'):
                records=[]
                for label in CLASSES:
                    for i in range(2):
                        path=directory/'synthetic_metadata'/split/(label+f'_{i:03d}.root')
                        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
                        st=path.stat();records.append(dict(name=path.name,path=str(path),size_bytes=st.st_size,mtime_ns=st.st_mtime_ns))
                inv['splits'][split]={'files':records}
            return inv
        inventory=R.root_call(metadata,rank,2)
        model=c.model.build_model();initial=R.parameter_digest(model);model_inventory=c.model.inventory(model);del model
        spec=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256=c.C.science_hash(),
            initial_parameter_sha256={'candidate':initial},model_inventories={'candidate':model_inventory},
            inventory=inventory,runtime={'gpu':{'cuda_rng_state_bytes':None}})
        def loader(split,inv,batch,**kw):return EngineFixtureLoader(c,split,batch,kw.get('rank',0)),None
        with patch.object(module,'build_loader',side_effect=loader),patch.object(module,'shutdown_loaders',return_value={}),\
                patch.object(P,'load_launch',return_value={}),patch.object(P,'check_storage',return_value={}):
            for output,limit in ((directory/'resumed',2),(directory/'resumed',4),(directory/'continuous',4)):
                R.ATTEMPT_LIMIT=limit;R.STOP=False;R.DEADLINE=float('inf')
                try:E.train(output,spec,torch.device('cpu'),rank,2)
                except SystemExit as stop:assert stop.code==75
                else:raise AssertionError('Incomplete production cannot complete or authorize evaluation')
            store=c.port('retention').CheckpointStore
            a=store(P.run_directory(directory/'resumed'),spec['content_hash']).load()
            b=store(P.run_directory(directory/'continuous'),spec['content_hash']).load()
            for key in ('model','optimizer'):S.compare(a['shared'][key],b['shared'][key])
            for actual,expected in zip(a['rank_states'],b['rank_states']):
                for key in ('rng','modes','scaler','loader_generators','streams'):S.compare(actual[key],expected[key],exact=True)
            assert a['state']['step']==4 and a['state']['exposure_train']=={'jets':2048}
            assert all(p['streams']['train']['consumed']==4 and p['streams']['val']['consumed']==0 for p in a['rank_states'])
            R.root_call(lambda:E.audit_resume(directory/'resumed',spec,a),rank,2)
            assert not (P.run_directory(directory/'resumed')/'training_complete.json').exists()
        # Also exercise the new real-loader control flow with genuine peer
        # communication, but synthetic loaders and explicitly CPU evidence.
        B=c.port('benchmark');native=R.fresh;R.ATTEMPT_LIMIT=None
        def fresh(arm,device,world,**kw):
            base,ddp,opt,_=native(arm,device,world,**kw)
            return base,ddp,opt,torch.amp.GradScaler('cpu',enabled=True)
        with patch.object(B,'build_loader',side_effect=loader),patch.object(B,'shutdown_loaders',return_value={}),\
                patch.object(R,'fresh',side_effect=fresh):
            proof=B.real_boundary(c,spec,directory/'root_probe',torch.device('cpu'),rank,2)
        proofs=R.gather(proof,2)
        c.port('evidence').validate_root_v2(proofs,spec,directory/'root_probe',{'cuda_rng_state_bytes':None})
        (directory/f'engine_rank{rank}.json').write_text(json.dumps(dict(complete=False,authorizes_training=False,
            engine_recovery=True,root_restored_again=proof['restored_again'],world=2,execution='CPU_GLOO_SYNTHETIC_LOADERS')))
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Real two-rank CPU backend unavailable')
def test_actual_two_rank_production_engine_resume_and_root_boundary(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_two_rank_engine_worker,args=((tmp_path/'engine_store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
    rows=[json.loads((tmp_path/f'engine_rank{r}.json').read_text()) for r in (0,1)]
    assert all(r['engine_recovery'] and r['root_restored_again'] and not r['authorizes_training'] for r in rows)
