"""Independent synthetic proofs only: no ROOT/test data, Slurm or CUDA required."""
import copy
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
import pytest
import torch

METHODS=('measurement_axial','sparse_code','mixed_orthogonal','reciprocal_refinement')
def ctx(method):return import_module('part_ev_'+method+'_sporc.context').context()

def test_prediction_file_labels_follow_locked_yaml():
    import yaml
    from part_ev_fullscale.data import DATA_CONFIG
    from part_ev_transformer_sporc.predictions import FILE_LABELS
    names={'ZJetsToNuNu':'QCD','HToBB':'Hbb','HToCC':'Hcc','HToGG':'Hgg','HToWW4Q':'H4q',
        'HToWW2Q1L':'Hqql','ZToQQ':'Zqq','WToQQ':'Wqq','TTBar':'Tbqq','TTBarLep':'Tbl'}
    labels=yaml.safe_load(DATA_CONFIG.read_text())['labels']['value']
    assert FILE_LABELS=={name:labels.index('label_'+label) for name,label in names.items()}

@pytest.mark.parametrize('method',METHODS)
def test_native_identity_and_independent_namespaces(method):
    torch.set_num_threads(2);c=ctx(method)
    native=c.source('model').build_model(trim=False);model=c.model.build_model(trim=False)
    c.restart.compare(model.state_dict(),native.state_dict(),exact=True)
    assert c.model.inventory(model)==c.source('model').inventory(native)
    assert sum(isinstance(m,torch.nn.SyncBatchNorm) for m in model.modules())==c.C.BN_MODULES
    assert len(list(model.parameters()))==c.C.GRADIENT_TENSORS
    assert c.C.recipe()['global_batch_size']==512
    assert c.C.POLICY['world_size']==2 and c.C.POLICY['local_batch']==256
    assert c.C.POLICY['single_training_allocation'] and not c.C.POLICY['allow_segmented']
    assert c.port('protocol').__package__==c.package

@pytest.mark.parametrize('method',METHODS)
def test_cpu_training_precision_restart_and_rejection(method,tmp_path):
    torch.set_num_threads(2);c=ctx(method);R=c.runtime;S=c.restart
    base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    xs,y=R.tensors(c.source('fixtures').batch(4,7),torch.device('cpu'))
    row=R.step(base,model,opt,scaler,xs,y,0,1,audit=True)
    assert row['skipped']==0 and row['diagnostics'] is not None
    json.dumps(row.get('mechanism_statistics'),allow_nan=False)
    if method=='sparse_code':
        assert set(row['mechanism_statistics'])=={str(i) for i in range(8)}
        assert all(len(v['c2_used'])==512 for v in row['mechanism_statistics'].values())
    state=c.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,exposure_train={'jets':4})
    authority={'probe':'cpu_serial_port'};private={k:torch.Generator().manual_seed(101).get_state() for k in ('train','val')}
    payload=S.snapshot(base,opt,scaler,state,authority,loader_generators=private,world=1)
    S.validate_payload(payload,base,authority,world=1)
    S.restore(payload,base,opt,scaler,authority,rank=0,world=1,apply_rng=True)
    S.exact_loaded(payload,base,opt,scaler,state,authority,private,1)
    for key in ('rank_states','world_size','shared'):
        wrong=copy.deepcopy(payload)
        if key=='rank_states':wrong[key]=[]
        elif key=='world_size':wrong[key]=2
        else:wrong[key]['model'].pop(next(iter(wrong[key]['model'])))
        with pytest.raises((ValueError,KeyError)):S.validate_payload(wrong,base,authority,world=1)

@pytest.mark.parametrize('method',METHODS)
def test_operational_transactions_and_fake_scheduler(method,tmp_path):
    c=ctx(method);result=c.port('benchmark').software_probe(c,tmp_path)
    assert result['unknown_no_retry'] and result['duplicate_rejected']
    assert result['initial_phases']==['prepare','benchmark','summary','dispatch']
    assert len(result['completion_rejections'])==6
    with pytest.raises(ValueError):c.engine.verify_history(tmp_path,c.engine.initial_state(),{},complete=True)

@pytest.mark.parametrize('method',METHODS)
def test_requests_uncapped_benchmark_and_candidate_only(method,tmp_path):
    c=ctx(method);s=c.port('submission');launch=dict(account='a',qos='q',python='/existing/python',single_training_allocation=True)
    req=s.request(tmp_path,launch,'benchmark')
    assert '--gres=gpu:a100:2' in req and '--partition=tier3' in req
    assert '--time='+str(c.C.MINUTES['benchmark']) in req
    plan=dict(authorizes_training=True,tasks=[c.C.TASK],recommendation=dict(segments=1,train_allocations_minutes=[20000],continuation_attempt_boundaries=[0,1000000],shutdown_margin_seconds=900))
    req=s.request(tmp_path,launch,'train',plan=plan)
    assert '--time=20000' in req
    with pytest.raises(ValueError):s.request(tmp_path,dict(launch,allocation_limit_hours=120),'train',plan=plan)
    with pytest.raises(ValueError):s.request(tmp_path,launch,'train')
    with pytest.raises(ValueError):s.request(tmp_path,launch,'train_001',plan=plan)

@pytest.mark.parametrize('method',METHODS)
def test_initialization_uses_declared_cpu_execution_width(method):
    c=ctx(method);torch.set_num_threads(1)
    model=c.model.build_model(trim=False)
    assert torch.get_num_threads()==c.C.PLATFORM['threads']==2
    native=c.source('model').build_model(trim=False)
    c.restart.compare(model.state_dict(),native.state_dict(),exact=True)

def test_owned_windows_extended_prefix_is_an_alias(tmp_path):
    import os
    P=ctx('sparse_code').protocol
    assert P.owned(tmp_path,'probes/packet.pt').is_relative_to(P.resolved_path(tmp_path))
    if os.name=='nt':
        extended=Path(chr(92)*2+'?'+chr(92)+str(tmp_path.resolve()))
        assert P.resolved_path(extended)==P.resolved_path(tmp_path)
    for bad in ('../escape','/absolute','probes\\hidden'):
        with pytest.raises(ValueError):P.owned(tmp_path,bad)

def _distributed_worker(rank,uri,root,methods):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(2);dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=180))
    try:
        for method in methods:
            c=ctx(method);R=c.runtime;S=c.restart;V=c.verification;out=Path(root)/method;out.mkdir(exist_ok=True)
            norm=V.normalization(c,torch.device('cpu'),rank,2,output=out)
            proof=V.gradients(c,torch.device('cpu'),rank,2,output=out)
            assert len(proof['active'])==c.C.GRADIENT_TENSORS
            base,ddp,opt,scaler=R.fresh('candidate',torch.device('cpu'),2,trim=False)
            xs,y=R.tensors(c.source('fixtures').batch(4,3 if rank==0 else 7),torch.device('cpu'))
            row=R.step(base,ddp,opt,scaler,xs,y,0,2,audit=True)
            assert row['skipped']==0
            state=c.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,exposure_train={'jets':8})
            auth={'probe':'two_rank_cpu'};private={k:torch.Generator().manual_seed(101+rank).get_state() for k in ('train','val')}
            R.seed_everything(101+rank)
            payload=S.snapshot(base,opt,scaler,state,auth,loader_generators=private,world=2)
            S.validate_payload(payload,base,auth,world=2)
            S.restore(payload,base,opt,scaler,auth,rank=rank,world=2,apply_rng=True)
            S.exact_loaded(payload,base,opt,scaler,state,auth,private,2)
            # Genuine one-rank overflow after populated optimizer state.
            scaler=torch.amp.GradScaler('cpu',enabled=True)
            before=S.cpu_copy(opt.state_dict());weights=S.cpu_copy(dict(base.named_parameters()))
            overflow=R.step(base,ddp,opt,scaler,xs,y,1,2,inject_overflow=True)
            assert overflow['skipped']==1 and overflow['scale']==32768.
            S.compare(opt.state_dict(),before,exact=True);S.compare(S.cpu_copy(dict(base.named_parameters())),weights,exact=True)
            (out/f'rank{rank}.json').write_text(json.dumps(dict(gradients=proof,normalization=norm,unequal_lengths=True,restart=True,joint_overflow=True)))
            c.model.close(base);del base,ddp,opt,scaler
    finally:dist.destroy_process_group()

def test_actual_two_rank_gloo_all_four(tmp_path):
    import torch.multiprocessing as mp
    uri=(tmp_path/'gloo_store').resolve().as_uri()
    mp.spawn(_distributed_worker,args=(uri,str(tmp_path),METHODS),nprocs=2,join=True)
    for method in METHODS:
        rows=[json.loads((tmp_path/method/f'rank{rank}.json').read_text()) for rank in (0,1)]
        assert all(row['joint_overflow'] for row in rows)
        c=ctx(method);model=c.model.build_model()
        spec={'model_inventories':{'candidate':c.model.inventory(model)}}
        c.port('evidence').validate_normalization([r['normalization'] for r in rows],tmp_path/method,actual=False)
        c.port('evidence').validate_gradients([r['gradients'] for r in rows],spec,tmp_path/method)

@pytest.mark.parametrize('method',METHODS)
def test_independent_full_finite_program_and_derivatives(method,tmp_path):
    torch.set_num_threads(2);c=ctx(method)
    proof=c.verification.math_checks(packet_root=tmp_path)
    c.port('evidence').validate_math(proof,packet_root=tmp_path)
    assert proof['passed'] is True

def _learning_worker(rank,uri,root):
    from datetime import timedelta
    import torch.distributed as dist
    torch.set_num_threads(2);dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=180))
    try:
        for method in METHODS:
            c=ctx(method);out=Path(root)/method;out.mkdir(exist_ok=True)
            base,ddp,opt,scaler,proof=c.verification.learning(c,torch.device('cpu'),rank,2,output=out)
            assert proof['final_loss_mean']<=.99*proof['initial_loss_mean']
            continuation=c.verification.continuation(c,base,ddp,opt,scaler,proof,torch.device('cpu'),rank,2,out/'probes/restart')
            (out/f'learning_rank{rank}.json').write_text(json.dumps(dict(learning=proof,continuation=continuation)))
            del base,ddp,opt,scaler
    finally:dist.destroy_process_group()

def test_actual_two_rank_learning_and_rolling_restart(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_learning_worker,args=((tmp_path/'learning_store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
    for method in METHODS:
        proof=json.loads((tmp_path/method/'learning_rank0.json').read_text())
        assert proof['learning']['successful_updates']==16
        assert len(proof['continuation']['trials'])==7

@pytest.mark.parametrize('method',METHODS)
def test_fail_closed_missing_admission(method,tmp_path):
    c=ctx(method);e=c.port('evidence')
    row=e.summarize({}, {}, {},packet_root=tmp_path)
    assert row['passed'] is False and row['recommendation'] is None

@pytest.mark.parametrize('method',METHODS)
def test_disposable_control_precision(method):
    torch.set_num_threads(2);c=ctx(method);R=c.runtime
    base,model,opt,scaler=R.fresh('control',torch.device('cpu'),1,trim=False)
    xs,y=R.tensors(c.source('fixtures').batch(4,3),torch.device('cpu'))
    row=R.step(base,model,opt,scaler,xs,y,0,1,audit=True)
    c.precision.validate(row['precision'],'torch.float32',candidate=False,inventory=c.precision.inventory(base),backward=True)

class _ToyInfinite(torch.utils.data.IterableDataset):
    def __iter__(self):
        worker=torch.utils.data.get_worker_info();number=0
        while True:
            yield torch.tensor([worker.id,number]);number+=1

@pytest.mark.parametrize('workers',(1,2))
def test_real_cooperative_worker_retirement(workers):
    c=ctx('sparse_code');L=c.port('loaders')
    loader=torch.utils.data.DataLoader(_ToyInfinite(),batch_size=4,num_workers=workers,
        persistent_workers=True,multiprocessing_context='spawn',generator=torch.Generator().manual_seed(101))
    loader=L.cooperative_loader(loader);iterator=iter(loader)
    first=next(iterator);assert first.shape==(4,2)
    row=L.shutdown_loader(loader)
    c.port('loader_evidence').validate_shutdown(row,workers,cuda=False)

@pytest.mark.parametrize('method',METHODS)
def test_frozen_dependency_closure(method,tmp_path):
    import os,shutil
    c=ctx(method);P=c.protocol;repo=Path(__file__).resolve().parents[1];source=tmp_path/'source'
    names={str(path.relative_to(repo).as_posix()) for package in P.SOURCE_PACKAGES for path in (repo/package).rglob('*.py')}
    names|=set(P.SOURCE_FILES)
    for name in names:
        assert P.source_allowed(name)
        path=repo/name
        if not path.is_file():raise AssertionError('Missing source closure '+name)
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    program="""import importlib,sys,torch
from pathlib import Path
torch.set_num_threads(1)
c=importlib.import_module(sys.argv[1]+'.context').context()
base,model,opt,scaler=c.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
x,y=c.runtime.tensors(c.source('fixtures').batch(4,3),torch.device('cpu'))
c.runtime.step(base,model,opt,scaler,x,y,0,1,audit=True)
for name in ('protocol','submission','engine','benchmark','evidence','restart','retention','status','verification'):c.port(name)
c.source('benchmark')
root=Path.cwd().resolve()
escaped=[name for name,module in tuple(sys.modules.items()) if name.startswith(('part_ev_','part_layerwise_')) and getattr(module,'__file__',None) and not Path(module.__file__).resolve().is_relative_to(root)]
assert not escaped,escaped
print('isolated source closure passed')
"""
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,'-B','-c',program,c.package],cwd=source,env=env,capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr

@pytest.mark.parametrize('method',METHODS)
def test_dispatch_reconstructs_instead_of_reading_green_summary(method,tmp_path):
    c=ctx(method);P=c.protocol;S=c.port('submission')
    P.write(tmp_path/'summary.json',P.hashed(dict(passed=True,authorizes_training=True)))
    with patch.object(P,'load_launch',return_value={'auto_production':True}),patch.object(S,'authenticate_dispatch'),patch.object(P,'production_spec',side_effect=ValueError('missing raw A100 proof')),patch.object(S,'submit_one') as submit:
        with pytest.raises(ValueError,match='raw A100'):S.dispatch(tmp_path)
        submit.assert_not_called()

class _SyntheticNativeLoader:
    def __init__(self,c,split,batch,rank):
        self.generator=torch.Generator().manual_seed(1001+rank)
        self.raw=c.source('fixtures').batch(batch,3,seed=101+rank)
    def __iter__(self):
        torch.rand((),generator=self.generator);number=0
        while True:
            row=copy.deepcopy(self.raw);row[0]['pf_features'][0,0,0]+=number*1e-4
            number+=1;yield row

def _engine_worker(rank,uri,root):
    from datetime import timedelta
    import torch.distributed as dist
    from part_ev_fullscale.data import CLASSES
    torch.set_num_threads(2);dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=180))
    try:
        for method in METHODS:
            c=ctx(method);R=c.runtime;S=c.restart;P=c.protocol;module=c.port('engine');E=c.engine
            directory=Path(root)/method;directory.mkdir(exist_ok=True)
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
            inv=R.root_call(metadata,rank,2)
            model=c.model.build_model();initial=R.parameter_digest(model);del model
            spec=dict(content_hash='a'*64,source_sha256='b'*64,science_sha256=c.C.science_hash(),
                initial_parameter_sha256={'candidate':initial},inventory=inv,runtime={'gpu':{'cuda_rng_state_bytes':None}})
            def loader(split,_inventory,batch,**kwargs):return _SyntheticNativeLoader(c,split,batch,kwargs.get('rank',0)),None
            with patch.object(module,'build_loader',side_effect=loader),patch.object(module,'shutdown_loaders',return_value={}),patch.object(P,'load_launch',return_value={}),patch.object(P,'check_storage',return_value={}):
                for output,limit in ((directory/'resumed',2),(directory/'resumed',4),(directory/'continuous',4)):
                    R.ATTEMPT_LIMIT=limit;R.STOP=False;R.DEADLINE=float('inf')
                    try:E.train(output,spec,torch.device('cpu'),rank,2)
                    except SystemExit as stop:assert stop.code==75
                    else:raise AssertionError('Incomplete training must stop without evaluation authorization')
                a=c.port('retention').CheckpointStore(P.run_directory(directory/'resumed'),spec['content_hash']).load()
                b=c.port('retention').CheckpointStore(P.run_directory(directory/'continuous'),spec['content_hash']).load()
                for key in ('model','optimizer'):S.compare(a['shared'][key],b['shared'][key])
                for actual,expected in zip(a['rank_states'],b['rank_states']):
                    for key in ('rng','modes','scaler','loader_generators','streams'):S.compare(actual[key],expected[key],exact=True)
                assert a['state']['step']==4 and a['state']['exposure_train']=={'jets':2048}
                assert all(p['streams']['train']['consumed']==4 and p['streams']['val']['consumed']==0 for p in a['rank_states'])
                R.root_call(lambda:E.audit_resume(directory/'resumed',spec,a),rank,2)
                assert not (P.run_directory(directory/'resumed')/'training_complete.json').exists()
    finally:dist.destroy_process_group()

def test_two_rank_production_engine_stream_recovery(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_engine_worker,args=((tmp_path/'engine_store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)

