"""Local software evidence only; CUDA/NCCL/two-node scaling remain remote."""
from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
import torch
from scripts import diagnose_part_ev_relational_gh_scaling as D
from scripts import submit_part_ev_relational_gh_scaling_diagnostic as L

P=L.policy()
torch.set_num_threads(2)


def sealed(value):return dict(value,content_hash=P.digest(value))


@pytest.fixture
def archived(tmp_path,request):
    campaign=tmp_path/'checkpoints/part_ev_relational_template/original';source=campaign/'source'
    source.mkdir(parents=True);(source/'example.py').write_text('archived = True\n')
    manifest={'example.py':P.sha(source/'example.py')};P.write_new(campaign/'source_manifest.json',manifest)
    environment={'torch_cuda':'local fixture; not hardware evidence'}
    launch=sealed(dict(schema='part_ev_relational_template_v1',platform='tigris',
        resources=dict(machine='aarch64',gpus=1,gpu='gh200'),environment=environment,
        source_sha256=P.digest(manifest),science_sha256='science',account='example-account',
        python=getattr(request,'param',L.TIGRIS_PYTHON)))
    spec=sealed(dict(schema=launch['schema'],source_sha256=launch['source_sha256'],science_sha256='science',
        launch_sha256=launch['content_hash'],environment=environment))
    bench=sealed(dict(schema=launch['schema'],source_sha256=launch['source_sha256'],science_sha256='science',
        launch_sha256=launch['content_hash'],campaign_sha256=spec['content_hash'],environment_sha256=P.digest(environment),
        complete=True,runtime=dict(platform='tigris',gpu={'name':'GH200 fixture, not real execution'})))
    for name,row in [('launch.json',launch),('campaign.json',spec),('benchmark.json',bench)]:P.write_new(campaign/name,row)
    return campaign,P.authenticate(campaign),tmp_path/'diagnostics/new_probe'


def test_stdlib_only_cli_help():
    for name in (L.FILES[1],L.FILES[2]):
        row=subprocess.run([sys.executable,'-B','-S',str(L.ROOT/'scripts'/name),'--help'],capture_output=True,text=True)
        assert row.returncode==0 and '--campaign' in row.stdout


def test_archived_evidence_is_bound_without_admitting_cost_failure(archived):
    campaign,identity,_=archived
    assert identity['benchmark']['complete']
    assert set(identity['evidence_files_sha256'])=={'launch.json','campaign.json','benchmark.json','source_manifest.json'}
    (campaign/'summary.json').write_text(json.dumps({'passed':False,'authorizes_training':False}))
    assert P.authenticate(campaign)['evidence_sha256']==identity['evidence_sha256']


@pytest.mark.parametrize('fault',['source','extra_source','benchmark','sealed_link','environment','incomplete'])
def test_changed_archived_authority_rejected(archived,fault):
    campaign,_,_=archived
    if fault=='source':(campaign/'source/example.py').write_text('changed')
    elif fault=='extra_source':(campaign/'source/unexpected.py').write_text('unexpected')
    else:
        path=campaign/'benchmark.json';row=json.loads(path.read_text());row.pop('content_hash')
        if fault=='benchmark':row['complete']=False
        if fault=='sealed_link':row['launch_sha256']='changed'
        if fault=='environment':row['environment_sha256']='changed'
        if fault=='incomplete':row['complete']=False
        path.write_text(json.dumps(row if fault=='benchmark' else sealed(row)))
    with pytest.raises(ValueError):P.authenticate(campaign)


def test_preview_has_no_output_or_scheduler_action(archived,monkeypatch,capsys):
    campaign,identity,out=archived;monkeypatch.setattr(L,'ROOT',campaign.parents[2])
    monkeypatch.setattr(L,'command',lambda *a,**k:pytest.fail('Preview ran scheduler'))
    assert L.main(['--campaign',str(campaign),'--output',str(out)])==0
    assert not out.exists() and json.loads(capsys.readouterr().out)['authorizes_training'] is False


@pytest.mark.parametrize('world',[1,2])
def test_exact_node_layout_and_shell(archived,world):
    campaign,identity,out=archived;args=L.request(out,identity['launch'],world,'123' if world==2 else None)
    assert '--nodes='+str(world) in args and '--ntasks='+str(world) in args
    assert '--ntasks-per-node=1' in args and '--gres=gpu:gh200:1' in args and '--time=30' in args
    text=L.worker_text(campaign,out,identity['launch'],world)
    assert '--standalone' not in text and '--nproc_per_node' not in text
    assert 'SLURM_JOB_NODELIST' in text and 'srun --kill-on-bad-exit=1' in text
    assert 'unset CUDA_VISIBLE_DEVICES' not in text and 'export CUDA_VISIBLE_DEVICES' not in text
    assert '--dependency=afterok:123' in args if world==2 else not any('dependency' in a for a in args)


def test_generated_shell_parses_with_real_bash(archived):
    _,identity,out=archived;L.freeze(identity,out)
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path('/bin/bash')
    if not bash.exists():pytest.skip('Local Bash unavailable; scheduler execution remains pending')
    for world in (1,2):
        row=subprocess.run([str(bash),'-n',str(out/f'worker_{world}.sh')],capture_output=True,text=True)
        assert row.returncode==0,row.stderr


def test_frozen_bundle_hashes_and_no_overwrite(archived):
    campaign,identity,out=archived;L.freeze(identity,out)
    for line in (out/'diagnostic.sha256').read_text().splitlines():
        sha,name=line.split('  ');assert P.sha(out/name)==sha
    assert b'\r\n' not in (out/'worker_2.sh').read_bytes()
    assert json.loads((out/'request.json').read_text())['declaration']==P.DECLARATION
    with pytest.raises(FileExistsError):L.freeze(identity,out)
    with pytest.raises(FileExistsError):P.write_new(out/'request.json',{})


def test_both_preflights_before_either_submission_and_dependency(archived,monkeypatch):
    _,identity,out=archived;calls=[]
    def preflight(i,o,requests):
        calls.append(('preflight',requests));return {}
    def command(args,**kwargs):calls.append(('submit',args));return str(100+len(calls))
    monkeypatch.setattr(L,'preflight',preflight);monkeypatch.setattr(L,'command',command)
    row=L.queue(identity,out)
    assert calls[0][0]=='preflight' and len(calls[0][1])==2
    assert len(calls)==3 and row['jobs']=={'1':'102','2':'103'} and not row['authorizes_training']
    assert '--dependency=afterok:102' in calls[2][1]
    assert json.loads((out/'world_2_submission_intent.json').read_text())['status']=='unknown'
    assert json.loads((out/'world_2_submission.json').read_text())['status']=='recorded'


@pytest.mark.parametrize('failure',['preflight','ack1','ack2','timeout1'])
def test_partial_or_unknown_never_blindly_retries(archived,monkeypatch,failure):
    _,identity,out=archived;calls=[]
    def preflight(*a):
        if failure=='preflight':raise RuntimeError('scheduler rejected')
        return {}
    def command(args,**kwargs):
        calls.append(args)
        if failure=='timeout1':raise subprocess.TimeoutExpired(args,180)
        if failure=='ack1' or (failure=='ack2' and len(calls)==2):return 'unrecognized'
        return '123'
    monkeypatch.setattr(L,'preflight',preflight);monkeypatch.setattr(L,'command',command)
    with pytest.raises((RuntimeError,ValueError,subprocess.TimeoutExpired)):L.queue(identity,out)
    assert len(calls)==(0 if failure=='preflight' else 2 if failure=='ack2' else 1)
    with pytest.raises(FileExistsError):L.queue(identity,out)


def mock_remote_preflight(monkeypatch,identity,*,changed_environment=False):
    """Scheduler/environment fixtures only; no actual remote checks."""
    calls=[]
    monkeypatch.setattr(L.platform,'system',lambda:'Linux');monkeypatch.setattr(L.platform,'machine',lambda:'aarch64')
    monkeypatch.setattr(L.shutil,'disk_usage',lambda _:SimpleNamespace(free=10*2**30))
    def command(args,**kwargs):
        calls.append(args)
        if args[0]=='scontrol':return 'PartitionName=tigris State=UP MaxNodes=UNLIMITED MaxTime=20-00:00:00'
        if args[0]=='squeue':return ''
        if args[0]==identity['launch']['python']:
            return json.dumps(dict(environment={'changed':True} if changed_environment else identity['spec']['environment'],nccl=True,cuda='fixture'))
        if args[:2]==['sbatch','--test-only']:return ''
        assert args[0]=='sbatch'
        return str(120+sum(a[0]=='sbatch' and '--test-only' not in a for a in calls))
    monkeypatch.setattr(L,'command',command)
    return calls


def test_actual_environment_preflight_and_test_only_both(archived,monkeypatch):
    _,identity,out=archived;L.freeze(identity,out);calls=mock_remote_preflight(monkeypatch,identity)
    env=L.preflight(identity,out,[L.request(out,identity['launch'],w) for w in (1,2)])
    assert sum(a[:2]==['sbatch','--test-only'] for a in calls)==2
    assert env['LD_LIBRARY_PATH'].startswith(str(Path(identity['launch']['python']).parent.parent/'lib'))


RESOLVED_TIGRIS_PYTHON='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python3.10'


def expected_alias(monkeypatch):
    """Model Tigris's bin/python symlink without requiring Windows symlink privileges."""
    original=Path.resolve
    def resolve(path,*args,**kwargs):
        return original(Path(RESOLVED_TIGRIS_PYTHON) if path==Path(L.TIGRIS_PYTHON) else path,*args,**kwargs)
    monkeypatch.setattr(Path,'resolve',resolve)


@pytest.mark.parametrize('archived',[RESOLVED_TIGRIS_PYTHON],indirect=True)
def test_preflight_accepts_archive_canonical_executable_and_preserves_argv(archived,monkeypatch):
    campaign,identity,out=archived;before={n:P.sha(campaign/n) for n in identity['evidence_files_sha256']}
    expected_alias(monkeypatch);calls=mock_remote_preflight(monkeypatch,identity)
    row=L.queue(identity,out)
    assert row['jobs'] and not row['authorizes_training']
    probes=[a for a in calls if a[0]==RESOLVED_TIGRIS_PYTHON]
    assert len(probes)==1 and probes[0][1:3]==['-B','-c']
    assert sum(a[:2]==['sbatch','--test-only'] for a in calls)==2
    text=(out/'worker_2.sh').read_text()
    assert str(Path(RESOLVED_TIGRIS_PYTHON)) in text
    assert {n:P.sha(campaign/n) for n in before}==before


@pytest.mark.parametrize('archived',[RESOLVED_TIGRIS_PYTHON],indirect=True)
def test_canonical_alias_still_rejects_changed_environment_before_submission(archived,monkeypatch):
    _,identity,out=archived;expected_alias(monkeypatch)
    calls=mock_remote_preflight(monkeypatch,identity,changed_environment=True)
    with pytest.raises(ValueError,match='Actual recorded environment'):L.queue(identity,out)
    assert not any(a[0]=='sbatch' for a in calls)
    assert not list(out.glob('*submission*'))


@pytest.mark.parametrize('archived',[
    '/usr/bin/python3.10',
    '/home/ryreu/miniforge3-aarch64/envs/different_env/bin/python3.10',
],indirect=True)
def test_preflight_rejects_other_resolved_executables_before_scheduler(archived,monkeypatch):
    _,identity,out=archived;L.freeze(identity,out);expected_alias(monkeypatch)
    calls=mock_remote_preflight(monkeypatch,identity)
    with pytest.raises(ValueError,match='Existing recorded interpreter required: recorded='):L.preflight(identity,out,[])
    assert not calls and not list(out.glob('*submission*'))


def test_actual_cpu_ranger_mean_gradient_and_scaler_step():
    from part_ev_fullscale.optimizer import Ranger
    torch.manual_seed(101);base=torch.nn.Linear(3,2);opt=Ranger(base.parameters())
    x=torch.randn(8,3);y=torch.arange(8)%2
    torch.nn.functional.cross_entropy(base(x),y).backward()
    old=D.state_hash(opt.state_dict());scaler=torch.amp.GradScaler('cpu',enabled=False)
    assert D.coordinated_step(opt,scaler,list(base.parameters()),torch.device('cpu'),1)==0
    assert opt.step_counter==1 and D.state_hash(opt.state_dict())!=old
    next(base.parameters()).grad.fill_(float('nan'))
    before=D.state_hash(dict(m=base.state_dict(),o=opt.state_dict()))
    with pytest.raises(FloatingPointError):D.coordinated_step(opt,scaler,list(base.parameters()),torch.device('cpu'),1)
    assert D.state_hash(dict(m=base.state_dict(),o=opt.state_dict()))==before


def test_enabled_cpu_scaler_overflow_preserves_complete_ranger_state():
    proof=D.overflow_probe(torch.device('cpu'),0,1)
    assert proof['passed'] and [r['skipped'] for r in proof['records']]==[0,1]
    assert proof['records'][1]['scale']==proof['records'][0]['scale']/2
    assert proof['records'][1]['lookahead']==proof['records'][0]['lookahead']==1


def test_actual_cpu_full_model_initializer_activation_and_gradients():
    from part_ev_relational_template import model as M,runtime as R
    initial=R.parameter_digest(M.build_model())
    spec={'initial_parameter_sha256':{'candidate':initial}}
    base,model,opt,scaler,identity=D.fresh(spec,torch.device('cpu'),1,'ordinary')
    assert identity['initial_sha256']==initial and identity['activated_sha256']!=initial
    other,_,_,_,other_id=D.fresh(spec,torch.device('cpu'),1,'ordinary')
    assert other_id==identity and R.parameter_digest(other)==R.parameter_digest(base)
    # Reuses the exact diagnostic correctness path, not a mock model.
    proof=D.gradient_probe(spec,torch.device('cpu'),0,1)
    assert proof['passed'] and proof['active_tensors']==309 and proof['optimizer_updates']==0


def gloo_worker(rank,init,output):
    import torch.distributed as dist
    from part_ev_fullscale.optimizer import Ranger
    torch.set_num_threads(1);dist.init_process_group('gloo',rank=rank,world_size=2,
        init_method=Path(init).as_uri(),timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(101);base=torch.nn.Linear(3,2);reference=deepcopy(base)
        model=torch.nn.parallel.DistributedDataParallel(base)
        rng=torch.Generator().manual_seed(88);x=torch.randn(8,3,generator=rng);y=torch.arange(8)%2
        torch.nn.functional.cross_entropy(reference(x),y).backward()
        torch.nn.functional.cross_entropy(model(x.chunk(2)[rank]),y.chunk(2)[rank]).backward()
        for p,q in zip(base.parameters(),reference.parameters()):torch.testing.assert_close(p.grad,q.grad,rtol=1e-6,atol=1e-7)
        opt=Ranger(base.parameters());scaler=torch.amp.GradScaler('cpu',init_scale=128.)
        opt.zero_grad(set_to_none=True);scaler.scale(model(x.chunk(2)[rank]).square().mean()).backward();scaler.unscale_(opt)
        assert D.coordinated_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==0
        before=D.state_hash(dict(m=base.state_dict(),o=opt.state_dict()))
        opt.zero_grad(set_to_none=True);scaler.scale(model(x.chunk(2)[rank]).square().mean()).backward();scaler.unscale_(opt)
        if rank==0:next(base.parameters()).grad.fill_(float('inf'))
        assert D.coordinated_step(opt,scaler,list(base.parameters()),torch.device('cpu'),2)==1
        assert before==D.state_hash(dict(m=base.state_dict(),o=opt.state_dict()))
        assert len(set(D.gather(before,2)))==1
        Path(output,f'gloo_{rank}.json').write_text(json.dumps(dict(passed=True,backend='local_CPU_Gloo_not_NCCL')))
    finally:dist.destroy_process_group()


def test_real_two_process_cpu_collective_gradient_and_joint_overflow(tmp_path):
    try:torch.distributed.ProcessGroupGloo.create_device(hostname='127.0.0.1')
    except RuntimeError as error:
        if str(error)!='makeDeviceForHostname(): unsupported gloo device':raise
        pytest.skip('Installed CPU wheel has no usable Gloo transport; actual cross-node NCCL remains pending')
    try:torch.multiprocessing.spawn(gloo_worker,args=(str(tmp_path/'gloo_init'),str(tmp_path)),nprocs=2,join=True)
    except torch.multiprocessing.ProcessRaisedException as error:
        if 'makeDeviceForHostname(): unsupported gloo device' not in str(error):raise
        pytest.skip('Installed CPU wheel advertises Gloo but has no usable transport; actual cross-node NCCL remains pending')
    assert all(json.loads((tmp_path/f'gloo_{r}.json').read_text())['passed'] for r in (0,1))


def test_real_cpu_profiler_summary_serializes_without_tensor_payloads():
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        with torch.profiler.record_function('diagnostic_nested'):torch.ones(3,3)@torch.ones(3,3)
    row=D.profile_summary(prof)
    assert row['events'] and any(x['name']=='diagnostic_nested' for x in row['operators'])
    assert any(x['self_cpu_us']>0 for x in row['operators'])
    json.dumps(row,allow_nan=False)


def test_real_frozen_model_dependency_closure(tmp_path):
    from part_ev_relational_template import protocol as original
    source=tmp_path/'source';source.mkdir()
    for package in original.SOURCE_PACKAGES:
        for item in (L.ROOT/package).rglob('*.py'):
            target=source/item.relative_to(L.ROOT);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(item,target)
    for relative in original.SOURCE_FILES:
        target=source/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(L.ROOT/relative,target)
    bundle=tmp_path/'bundle';bundle.mkdir()
    for name in L.FILES:shutil.copyfile(L.ROOT/'scripts'/name,bundle/name)
    env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    code=('import sys, pathlib; sys.path.insert(0,sys.argv[2]); '
        'import diagnose_part_ev_relational_gh_scaling as d; '
        'from part_ev_relational_template import protocol as p,model as m,runtime as r; '
        'x=m.build_model(trim=False,checkpointed=True); env=p.runtime_environment(); '
        'assert env["constructor_compatibility"]["candidate"]["initial_sha256"]==r.parameter_digest(x); '
        'root=pathlib.Path(sys.argv[1]).resolve(); '
        'assert all(pathlib.Path(v.__file__).resolve().is_relative_to(root) '
        'for n,v in tuple(sys.modules.items()) if n.split(".")[0] in p.SOURCE_PACKAGES and getattr(v,"__file__",None)); '
        'print("frozen dependency closure passed; no data opened")')
    row=subprocess.run([sys.executable,'-B','-c',code,str(source),str(bundle)],cwd=bundle,env=env,
        capture_output=True,text=True,timeout=90)
    assert row.returncode==0,row.stdout+row.stderr
    assert 'frozen dependency closure passed' in row.stdout


def timing_rows(world):
    return [dict(rank=rank,world=world,diagnostic_complete=True,authorizes_training=False,
        declaration_sha256=P.digest(P.DECLARATION),evidence_sha256='local_test_fixture',peers=[],
        cases=[dict(case=case,global_input_sha256=case,identity={'activated_sha256':case},local_events=512//world,
            particles=128,windows=[dict(steps=n,seconds=n*(1.1+rank/10)) for n in P.DECLARATION['windows']])
            for case in P.CASES]) for rank in range(world)]


@pytest.mark.parametrize('fault',['rank','case','window','input','replica','batch','negative_time','nan_time','admitting'])
def test_summary_rejects_incomplete_or_mismatched_timing(fault):
    rows=timing_rows(2);r=rows[1];c=r['cases'][0]
    if fault=='rank':r['rank']=0
    elif fault=='case':r['cases'].pop()
    elif fault=='window':c['windows'].pop()
    elif fault=='input':c['global_input_sha256']='changed'
    elif fault=='replica':c['identity']['activated_sha256']='changed'
    elif fault=='batch':c['local_events']=512
    elif fault=='negative_time':c['windows'][0]['seconds']=-1
    elif fault=='nan_time':c['windows'][0]['seconds']=float('nan')
    elif fault=='admitting':r['authorizes_training']=True
    with pytest.raises(ValueError):D.summarize(rows,2)


def test_worst_rank_windows_and_complete_matching_baseline():
    summary=D.summarize(timing_rows(2),2);base=D.summarize(timing_rows(1),1)
    assert all(abs(c['seconds_per_attempt']-1.2)<1e-8 for c in summary['cases'])
    D.compare_baseline(base,summary)
    assert all(abs(c['compute_speedup']-1.1/1.2)<1e-8 for c in summary['cases'])
    base['cases'].pop()
    with pytest.raises(ValueError):D.compare_baseline(base,summary)


