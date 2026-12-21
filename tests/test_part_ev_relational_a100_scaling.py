"""Local software/CPU evidence only; these fixtures do not measure A100 speed."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from scripts import submit_part_ev_relational_a100_scaling as S
from scripts import diagnose_part_ev_relational_a100_scaling as D
from tests.test_part_ev_relational_compiled_scaling import rank_rows as gh_rows

P=S.P
torch.set_num_threads(2)


def sealed(row):return dict(row,content_hash=P.digest(row))


@pytest.fixture
def archived(tmp_path):
    campaign=tmp_path/'checkpoints/part_ev_relational_template_sporc/original';source=campaign/'source'
    source.mkdir(parents=True);(source/'example.py').write_text('archived = True\n')
    manifest={'example.py':P.sha(source/'example.py')};P.write_new(campaign/'source_manifest.json',manifest)
    environment={'fixture':'metadata only, not an installed CUDA runtime'}
    launch=sealed(dict(schema='part_ev_relational_template_sporc_v1',platform='sporc',
        resources=dict(machine='x86_64',gpus=2,gpu='a100'),environment=environment,
        source_sha256=P.digest(manifest),science_sha256='fixture science',account='fixture-account',python=P.PYTHON))
    spec=sealed(dict(schema=launch['schema'],source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],
        launch_sha256=launch['content_hash'],environment=environment,parameters={'candidate':2358233},
        tasks=[dict(seed=101,recipe='ranger_full_v1')],initial_parameter_sha256={'candidate':'CPU fixture'},
        recipes={'ranger_full_v1':dict(global_batch_size=512,total_steps=1000000,steps_per_epoch=20000,validation_events_per_epoch=1280000)}))
    timing=dict(windows=[dict(seconds=12.,steps=10)])
    candidate=dict(training=[timing,timing],stress=[dict(seconds=16.,measured_steps=10)]*2,
        pathological=[{k:dict(seconds=17.,measured_steps=10) for k in P.CASES[1:]}]*2,
        validation=dict(events=128000,seconds=100.),io=dict(restart_seconds=2.,weights_seconds=.2),
        cold_start_seconds=60.,replay_timing=dict(train_seconds_per_batch=.01))
    bench=sealed(dict(schema=launch['schema'],source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],
        launch_sha256=launch['content_hash'],campaign_sha256=spec['content_hash'],environment_sha256=P.digest(environment),
        complete=True,job_id='123',admission_audit_seconds=3.,models={'candidate':candidate},
        runtime=dict(platform='sporc',world_size=2,gpu={'name':'A100 fixture'})))
    for name,row in [('launch.json',launch),('campaign.json',spec),('benchmark.json',bench)]:P.write_new(campaign/name,row)
    (campaign/'payload.pt').write_text('must never be opened')
    (campaign/'events.root').write_text('must never be opened')
    return campaign,P.authenticate(campaign),tmp_path/'diagnostics/new_probe'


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


def test_preview_is_read_only_and_never_runs_scheduler(archived,monkeypatch,capsys):
    campaign,identity,out=archived;monkeypatch.setattr(S,'ROOT',campaign.parents[2])
    monkeypatch.setattr(S.L,'command',lambda *a,**k:pytest.fail('Preview ran scheduler'))
    assert S.main(['--campaign',str(campaign),'--output',str(out)])==0
    row=json.loads(capsys.readouterr().out)
    assert not out.exists() and not row['authorizes_training'] and not row['production_submission']
    assert row['declaration']['worlds']==[2,4] and row['declaration']['global_batch']==512


def test_archive_reads_metadata_and_source_only_even_when_failed_admission_exists(archived,monkeypatch):
    campaign,identity,_=archived
    (campaign/'summary.json').write_text('{"passed":false,"authorizes_training":false}')
    original=Path.open
    def bounded(path,*args,**kwargs):
        assert path.suffix in ('.json','.py'),str(path)
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',bounded)
    assert P.authenticate(campaign)['cost_anchor']==identity['cost_anchor']


@pytest.mark.parametrize('fault',['source','extra_source','seal','incomplete','environment','world','recipe','seed','population'])
def test_changed_archive_or_recipe_is_rejected(archived,fault):
    campaign,_,_=archived
    if fault in ('source','extra_source'):
        (campaign/'source'/('example.py' if fault=='source' else 'extra.py')).write_text('changed')
    else:
        path=campaign/('campaign.json' if fault in ('recipe','seed') else 'benchmark.json')
        r=json.loads(path.read_text());r.pop('content_hash')
        if fault=='seal':r['complete']=False
        elif fault=='incomplete':r['complete']=False
        elif fault=='environment':r['environment_sha256']='changed'
        elif fault=='world':r['runtime']['world_size']=4
        elif fault=='recipe':r['recipes']['ranger_full_v1']['total_steps']=999999
        elif fault=='seed':r['tasks'][0]['seed']=202
        elif fault=='population':r['models']['candidate']['validation']['events']=1
        path.write_text(json.dumps(r if fault=='seal' else sealed(r)))
    with pytest.raises(ValueError):P.authenticate(campaign)


def test_one_four_gpu_allocation_and_sequential_shell(archived):
    campaign,identity,out=archived;S.freeze(identity,out);args=S.request(out,identity['launch'])
    assert all(a in args for a in ('--nodes=1','--ntasks=1','--gres=gpu:a100:4','--time=60',
        '--cpus-per-task=16','--mem=128G','--no-requeue'))
    text=(out/'worker.sh').read_text()
    assert text.index('--nproc-per-node=2')<text.index('--nproc-per-node=4')
    assert text.count('--standalone')==2 and 'set -euo pipefail' in text
    assert 'export CUDA_VISIBLE_DEVICES' not in text and 'unset CUDA_VISIBLE_DEVICES' not in text
    assert 'sbatch' not in text and 'module load' not in text and 'pip install' not in text
    assert 'TORCHINDUCTOR_COMPILE_THREADS=1' in text
    for key,value in S.K.paths().items():assert f'export {key}={value}' in text
    assert S.K.POLICY['target']=='x86_64-pc-linux-gnu' and 'neoverse' not in text
    bash=Path('C:/Program Files/Git/bin/bash.exe') if os.name=='nt' else Path('/bin/bash')
    if bash.exists():
        result=subprocess.run([str(bash),'-n',str(out/'worker.sh')],capture_output=True,text=True)
        assert result.returncode==0,result.stderr


def remote_fixture(monkeypatch,identity,fault=None):
    calls=[]
    monkeypatch.setattr(S.platform,'system',lambda:'Linux');monkeypatch.setattr(S.platform,'machine',lambda:'x86_64')
    monkeypatch.setattr(S.shutil,'disk_usage',lambda _:SimpleNamespace(free=10*2**30))
    def compiler(env):
        calls.append(['compiler'])
        assert all(env[k]==v for k,v in S.K.paths().items())
        if fault=='compiler':raise S.K.ToolchainError('fixture compiler rejection',dict(passed=False,authorizes_training=False))
        return dict(passed=True,policy=S.K.POLICY)
    monkeypatch.setattr(S.K,'probe',compiler)
    def command(args,**kwargs):
        calls.append(args)
        if args[0]=='scontrol':return 'PartitionName=tier3 State=UP MaxTime='+('00:30:00' if fault=='limit' else '20-00:00:00')
        if args[0]=='sinfo':return 'fixture|gpu:a100:'+('2' if fault=='nodes' else '4')+'|alloc'
        if args[0]=='squeue':return ''
        if args[0]==identity['launch']['python']:
            assert 'from part_ev_relational_template_sporc.protocol' in args[-1] and 'load_launch(' in args[-1]
            if fault=='timeout':raise subprocess.TimeoutExpired(args,180,output=b'partial',stderr=b'rel_solver_preflight:import_torch\n')
            return json.dumps(dict(environment={} if fault=='environment' else identity['spec']['environment'],
                cuda='CPU metadata fixture',nccl=fault!='nccl',compiler_modules={'compile_fx':True,'backend_registry':True}))
        assert args[0]=='sbatch'
        if '--test-only' in args:
            if fault=='request':raise RuntimeError('fixture QoS/request rejection')
            return ''
        assert Path(args[-1]).with_name('submission_intent.json').exists()
        return 'unknown' if fault=='ack' else '2468'
    monkeypatch.setattr(S.L,'command',command)
    return calls


def test_all_preflights_before_one_submission_with_durable_intent(archived,monkeypatch):
    _,identity,out=archived;calls=remote_fixture(monkeypatch,identity)
    row=S.queue(identity,out)
    assert row['job_id']=='2468' and not row['production_submission']
    submits=[i for i,a in enumerate(calls) if a[0]=='sbatch' and '--test-only' not in a]
    checks=[i for i,a in enumerate(calls) if a[:2]==['sbatch','--test-only']]
    assert len(submits)==len(checks)==1 and checks[0]<submits[0] and calls[0]==['compiler']
    assert json.loads((out/'preflight_resources.json').read_text())['account_qos_request_test_passed']


@pytest.mark.parametrize('fault',['compiler','limit','nodes','environment','nccl','timeout','request','ack'])
def test_failed_preflight_or_unknown_ack_never_retries_or_dispatches(archived,monkeypatch,fault):
    _,identity,out=archived;calls=remote_fixture(monkeypatch,identity,fault)
    with pytest.raises((ValueError,RuntimeError)):S.queue(identity,out)
    submits=[a for a in calls if a[0]=='sbatch' and '--test-only' not in a]
    assert len(submits)==int(fault=='ack')
    with pytest.raises(FileExistsError):S.queue(identity,out)
    if fault=='timeout':
        r=json.loads((out/'preflight_runtime_failure.json').read_text())
        assert r['before_submission'] and r['last_stage']=='import_torch' and r['timeout_seconds']==180


@pytest.fixture
def import_boundary(tmp_path,monkeypatch):
    """Real Python -c resolution with conflicting live/frozen project packages."""
    live=tmp_path/'live_checkout';campaign=tmp_path/'archived_campaign';source=campaign/'source'
    out=tmp_path/'probe';out.mkdir()
    for root in (live,source):
        package=root/'part_ev_relational_template_sporc';package.mkdir(parents=True)
        (package/'__init__.py').write_text('')
    (live/'part_ev_relational_template_sporc/protocol.py').write_text(
        'def load_launch(*args,**kwargs):\n'
        '    raise ValueError("Worker imported live checkout instead of frozen source")\n'
        'def runtime_environment():return {"origin":"live"}\n')
    (source/'part_ev_relational_template_sporc/protocol.py').write_text(
        'from pathlib import Path\nimport os\n'
        'def load_launch(output,*,worker=False):\n'
        '    assert worker is True\n'
        '    if Path(__file__).resolve().parents[1]!=Path(output)/"source":\n'
        '        raise ValueError("Worker imported live checkout instead of frozen source")\n'
        '    if os.environ.get("REJECT_FROZEN_FIXTURE"):\n'
        '        raise ValueError("Frozen source closure rejection sentinel")\n'
        'def runtime_environment():return {"origin":str(Path(__file__).resolve())}\n')
    env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    env.pop('REJECT_FROZEN_FIXTURE',None)
    monkeypatch.chdir(live)
    return dict(campaign=campaign,source=source,launch={'python':sys.executable}),out,env


def test_runtime_probe_reproduces_cwd_shadowing_and_selects_frozen_imports(import_boundary):
    identity,out,env=import_boundary
    script=S.runtime_probe_script(identity)
    prefix='sys.path.insert(0,'+repr(str(identity['source']))+')\n'
    assert script.index(prefix)<script.index('import torch')
    old=subprocess.run([sys.executable,'-B','-c',script.replace(prefix,'',1)],env=env,capture_output=True,text=True)
    assert old.returncode!=0 and 'Worker imported live checkout instead of frozen source' in old.stderr
    result=S.runtime_probe(identity,out,env)
    assert result['environment']['origin']==str((identity['source']/'part_ev_relational_template_sporc/protocol.py').resolve())
    assert result['compiler_modules']=={'compile_fx':True,'backend_registry':True}
    assert not (out/'preflight_runtime_failure.json').exists()


def test_runtime_probe_keeps_frozen_source_guard_and_failure_evidence(import_boundary):
    identity,out,env=import_boundary;env['REJECT_FROZEN_FIXTURE']='1'
    with pytest.raises(RuntimeError,match='preflight failed before sbatch'):S.runtime_probe(identity,out,env)
    failure=json.loads((out/'preflight_runtime_failure.json').read_text())
    assert failure['before_submission'] and not failure['authorizes_training']
    assert failure['last_stage']=='import_runtime_metadata'
    assert 'Frozen source closure rejection sentinel' in failure['stderr_tail']


def test_parent_still_clears_all_nccl_settings(archived,monkeypatch):
    monkeypatch.setenv('NCCL_SOCKET_IFNAME','fixture_interface')
    monkeypatch.setenv('TORCH_NCCL_ASYNC_ERROR_HANDLING','0')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1,2,3')
    env=S.environment(archived[1])
    assert P.nccl_environment(env)=={} and env['CUDA_VISIBLE_DEVICES']=='0,1,2,3'


@pytest.mark.parametrize('environment',[
    {},{'TORCH_NCCL_ASYNC_ERROR_HANDLING':'0'},{'TORCH_NCCL_ASYNC_ERROR_HANDLING':'2'},
    {'TORCH_NCCL_ASYNC_ERROR_HANDLING':'3'},{'TORCH_NCCL_ASYNC_ERROR_HANDLING':' 1'},
    {'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1','NCCL_SOCKET_IFNAME':'fixture_interface'},
    {'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1','NCCL_IB_DISABLE':'1'},
    {'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1','NCCL_P2P_DISABLE':'1'},
    {'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1','NCCL_ALGO':'Ring'},
    {'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1','NCCL_DEBUG':'INFO'},
    {'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1','TORCH_NCCL_BLOCKING_WAIT':'0'},
])
def test_worker_rejects_every_setting_except_exact_torchrun_default(environment):
    with pytest.raises(ValueError,match='Expected only torchrun default'):P.validate_nccl_environment(environment)


@pytest.mark.parametrize('world',[2,4])
def test_real_torchrun_agent_injects_the_allowed_default(world,monkeypatch):
    """Use installed agent environment construction, without sockets/processes/GPUs."""
    from torch.distributed.elastic.agent.server import local_elastic_agent as agent_module
    monkeypatch.setattr(os,'environ',dict(os.environ))
    for key in list(P.nccl_environment(os.environ)):os.environ.pop(key)
    captured={}
    def launch(**kwargs):
        captured.update(kwargs['envs'])
        return SimpleNamespace(pids=lambda:{i:1000+i for i in kwargs['envs']})
    monkeypatch.setattr(agent_module,'start_processes',launch)
    spec=SimpleNamespace(max_restarts=0,rdzv_handler=SimpleNamespace(use_agent_store=True,get_run_id=lambda:'fixture'),
        local_world_size=world,role='fixture',args=(),entrypoint='not_executed',virtual_local_rank=False,
        numa_options=None,duplicate_stdout_filters=None,duplicate_stderr_filters=None)
    group=SimpleNamespace(spec=spec,store=object(),group_rank=0,group_world_size=1,master_addr='not_connected',master_port=1234,
        workers=[SimpleNamespace(local_rank=i,global_rank=i,role_rank=i,world_size=world,role_world_size=world) for i in range(world)])
    agent=SimpleNamespace(_remaining_restarts=0,_log_line_prefix_template=None,_logs_specs=object(),_start_method='spawn',
        _setup_local_watchdog=lambda **kwargs:None,_setup_healthcheck=lambda:None)
    agent._set_local_rank_env=lambda env,rank,config:agent_module.LocalElasticAgent._set_local_rank_env(agent,env,rank,config)
    agent_module.LocalElasticAgent._start_workers(agent,group)
    assert len(captured)==world
    for rank,env in captured.items():
        assert env['LOCAL_RANK']==str(rank) and env['WORLD_SIZE']==str(world)
        # This is exactly the nonempty prefix that the old blanket guard rejected.
        assert P.nccl_environment(env)=={'TORCH_NCCL_ASYNC_ERROR_HANDLING':'1'}
        assert P.validate_nccl_environment(env)==P.WORKER_NCCL_ENVIRONMENT


def test_rejected_worker_environment_is_saved_before_compiler_or_cuda(archived,monkeypatch):
    campaign,identity,out=archived;S.freeze(identity,out)
    monkeypatch.setattr(D,'__file__',str(out/P.FILES[1]));monkeypatch.setenv('RANK','0')
    monkeypatch.setenv('TORCH_NCCL_ASYNC_ERROR_HANDLING','1');monkeypatch.setenv('NCCL_P2P_DISABLE','1')
    monkeypatch.setattr(D.K,'probe',lambda *a:pytest.fail('Environment rejection reached compiler'))
    monkeypatch.setattr(D.D,'setup',lambda *a:pytest.fail('Environment rejection reached CUDA'))
    with pytest.raises(ValueError,match='Expected only torchrun default'):
        D.main(['--campaign',str(campaign),'--output',str(out),'--world','2'])
    row=json.loads((out/'world_2_rank_0.json').read_text())
    assert row['phase']=='worker_environment' and not row['diagnostic_complete']
    assert row['nccl_environment']['NCCL_P2P_DISABLE']=='1' and not row['nccl_environment_validated']


def rows(world,anchor):
    result=gh_rows(world)
    gpu=dict(name='A100 labelled controller fixture',capability=[8,0],memory=40*2**30,driver='fixture',torch='fixture')
    uuids=[f'fixture_GPU_{i}' for i in range(4)]
    peers=[dict(rank=i,local_rank=i,hostname='fixture_same_host',job_id='2468',uuid=uuids[i],visible_gpu_uuids=uuids,gpu=gpu) for i in range(world)]
    for r in result:
        r.update(schema=P.SCHEMA,declaration_sha256=P.digest(P.DECLARATION),peers=peers,cost_anchor=anchor,
            qualification_and_possible_compile_seconds=1.,
            nccl_environment=dict(P.WORKER_NCCL_ENVIRONMENT),nccl_environment_validated=True)
        r['normalization']['unequal_population']=P.POPULATIONS[str(world)]
        r['host_compiler'].update(policy=D.K.POLICY,compilers={key:dict(path=D.K.paths()[key],
            target=D.K.POLICY['target'],sha256=D.K.POLICY[digest]) for key,digest in (('CC','cc_sha256'),('CXX','cxx_sha256'))})
        for c in r['cases']:
            c['warmup_and_possible_compile_seconds']=1.
            c['final_numerical_health']=dict(passed=True,model_finite=True,optimizer_finite=True,scaler_finite=True)
    return deepcopy(result)


def test_worst_rank_window_and_scaling_can_report_a_slowdown(archived):
    anchor=archived[1]['cost_anchor'];a=D.summarize(rows(2,anchor),2);b=D.summarize(rows(4,anchor),4)
    assert all(c['seconds_per_attempt']==pytest.approx(1.3) for c in a['cases'])
    assert all(c['seconds_per_attempt']==pytest.approx(1.5) for c in b['cases'])
    D.compare_baseline(a,b)
    assert all(c['compute_speedup']==pytest.approx(1.3/1.5) for c in b['cases'])
    assert not b['authorizes_training'] and not b['production_submission']


@pytest.mark.parametrize('fault',['missing_rank','rank','case','source','host','uuid','window','nan','batch',
    'input','replica','history','skip','recompile','no_compile','memory','compiler','overflow','normalization','gradient','numeric','cost','clock','final_health','transport','async_error_handling','unchecked_environment'])
def test_summary_rejects_incomplete_or_wrong_four_rank_evidence(archived,fault):
    packet=rows(4,archived[1]['cost_anchor']);r=packet[-1];c=r['cases'][0]
    if fault=='missing_rank':packet.pop()
    elif fault=='rank':r['rank']=0
    elif fault=='case':r['cases'].pop()
    elif fault=='source':r['diagnostic_sha256']='changed'
    elif fault=='host':r['peers'][-1]['hostname']='other_host'
    elif fault=='uuid':r['peers'][-1]['uuid']=r['peers'][0]['uuid']
    elif fault=='window':c['windows'].pop()
    elif fault=='nan':c['windows'][0]['seconds']=float('nan')
    elif fault=='batch':c['local_events']=256
    elif fault=='input':c['global_input_sha256']='changed'
    elif fault=='replica':c['identity']['activated_sha256']='changed'
    elif fault=='history':c['history'].pop()
    elif fault=='skip':c['history'][10]['skipped']=1
    elif fault=='recompile':c['graphs_after_profile']+=1
    elif fault=='no_compile':c['compiled_blocks']=0
    elif fault=='memory':c['peak_bytes']['reserved']=40*2**30
    elif fault=='compiler':r['host_compiler']['compilers']['CC']['sha256']='changed'
    elif fault=='overflow':r['joint_overflow']['records'][1]['skipped']=0
    elif fault=='normalization':r['normalization']['unequal_population']=[2,2,2,2]
    elif fault=='gradient':r['gradients']['cases'][0]['gradients'].pop('fixture_parameter_0')
    elif fault=='numeric':r['full_model_qualification'][0]['gradients']['fixture_parameter_0']['maximum_tolerance_ratio']=1.01
    elif fault=='cost':r['cost_anchor']=dict(r['cost_anchor'],restart_seconds=.0001)
    elif fault=='clock':c['history'][10]['learning_rate']=.01
    elif fault=='final_health':c['final_numerical_health']['optimizer_finite']=False
    elif fault=='transport':r['nccl_environment']['NCCL_SOCKET_IFNAME']='fixture_interface'
    elif fault=='async_error_handling':r['nccl_environment']['TORCH_NCCL_ASYNC_ERROR_HANDLING']='0'
    elif fault=='unchecked_environment':r['nccl_environment_validated']=False
    with pytest.raises(ValueError):D.summarize(packet,4)


def test_projection_keeps_full_recipe_margin_writes_and_shutdown(archived):
    anchor=archived[1]['cost_anchor'];a=P.project(1.,anchor,2);b=P.project(1.,anchor,4)
    expected=1.3*(1000000*1.01+500*100+1105*2+51*.2+60+3)+900
    assert a['allocation_minutes']==math.ceil(expected/60)
    assert b['allocation_days']==a['allocation_days'] and b['gpu_hours']==2*a['gpu_hours']
    assert a['attempts']==1000000 and a['committed_checks']==50 and a['margin']==1.3
    assert a['conditional'] and not a['authorizes_training'] and 'unmeasured' in a['assumptions']
    with pytest.raises(ValueError):P.project(float('nan'),anchor,4)


def test_raw_baseline_reconstruction_rejects_forged_projection(archived,monkeypatch):
    _,identity,out=archived;S.freeze(identity,out)
    packet=rows(2,identity['cost_anchor'])
    for r in packet:
        r['evidence_sha256']=identity['evidence_sha256'];r['diagnostic_sha256']=P.verify_bundle(out,identity)
    for r in packet:P.write_new(out/f'world_2_rank_{r["rank"]}.json',r)
    a=D.publish_summary(out,packet,2)
    assert D.load_baseline(out)==a
    changed=deepcopy(a);changed['conditional_projection']['allocation_days']=.1
    (out/'world_2_summary.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='reconstructed'):D.load_baseline(out)


def test_complete_pair_publishes_only_authenticated_nonadmitting_comparison(archived):
    _,identity,out=archived;S.freeze(identity,out)
    for world in (2,4):
        packet=rows(world,identity['cost_anchor'])
        for r in packet:
            r['evidence_sha256']=identity['evidence_sha256']
            r['diagnostic_sha256']=P.verify_bundle(out,identity)
            P.write_new(out/f'world_{world}_rank_{r["rank"]}.json',r)
        D.publish_summary(out,packet,world)
    r=json.loads((out/'comparison.json').read_text())
    assert r['diagnostic_complete'] and not r['production_submission'] and not r['authorizes_training']
    assert set(r['conditional_projections'])=={'2','4'} and len(r['cases'])==5
    assert r['summary_files']['4']['sha256']==P.sha(out/'world_4_summary.json')


def test_allocated_compiler_failure_is_saved_before_cuda(archived,monkeypatch):
    campaign,identity,out=archived;S.freeze(identity,out)
    monkeypatch.setattr(D,'__file__',str(out/P.FILES[1]));monkeypatch.setenv('RANK','0')
    monkeypatch.setenv('TORCH_NCCL_ASYNC_ERROR_HANDLING','1')
    def fail(env):raise D.K.ToolchainError('compiler sentinel',dict(passed=False,authorizes_training=False))
    monkeypatch.setattr(D.K,'probe',fail);monkeypatch.setattr(D.D,'setup',lambda *a:pytest.fail('Reached CUDA'))
    with pytest.raises(D.K.ToolchainError):D.main(['--campaign',str(campaign),'--output',str(out),'--world','2'])
    r=json.loads((out/'world_2_rank_0.json').read_text())
    assert r['phase']=='host_compiler' and not r['diagnostic_complete'] and not r['authorizes_training']


def test_six_rank_cache_paths_are_disjoint(tmp_path,monkeypatch):
    monkeypatch.setattr(os,'environ',dict(PATH='unchanged'))
    caches=[D.configure_caches(tmp_path,w,r) for w in (2,4) for r in range(w)]
    assert len({c['TRITON_CACHE_DIR'] for c in caches})==6
    assert os.environ['PATH']=='unchanged'
    with pytest.raises(ValueError):D.configure_caches(tmp_path,4,4)


@pytest.mark.parametrize('fault',['other_job','other_host','other_runtime','other_input','other_cost','other_gpu_pool'])
def test_cross_world_comparison_requires_one_matched_allocation(archived,fault):
    anchor=archived[1]['cost_anchor'];prior=D.summarize(rows(2,anchor),2);current=D.summarize(rows(4,anchor),4)
    if fault=='other_job':current['peers'][0]['job_id']='999'
    elif fault=='other_host':current['peers'][0]['hostname']='other'
    elif fault=='other_runtime':current['peers'][0]['gpu']['torch']='other'
    elif fault=='other_input':current['cases'][0]['global_input_sha256']='other'
    elif fault=='other_cost':current['cost_anchor']=dict(anchor,restart_seconds=.01)
    elif fault=='other_gpu_pool':current['peers'][0]['visible_gpu_uuids']=['other']*4
    with pytest.raises(ValueError):D.compare_baseline(prior,current)


def test_failed_case_retains_actual_disposable_ranger_progress(archived,monkeypatch):
    from part_ev_fullscale.optimizer import Ranger
    from part_ev_relational_template import runtime as R,matching
    from part_ev_screen import data
    out=archived[2];out.mkdir(parents=True)
    base=torch.nn.Linear(3,2);opt=Ranger(base.parameters());scaler=torch.amp.GradScaler('cpu',enabled=False)
    raw=({'x':torch.ones(512,3)},{'y':torch.arange(512)%2},{})
    monkeypatch.setattr(R,'fixed_batch',lambda *a:raw)
    monkeypatch.setattr(R,'tensors',lambda *a:([torch.ones(4,3)],torch.tensor([0,1,0,1])))
    monkeypatch.setattr(R,'input_health',lambda *a:None)
    monkeypatch.setattr(data,'batch_fingerprint',lambda *a:'CPU metadata fixture')
    monkeypatch.setattr(D.D,'fresh',lambda *a:(base,base,opt,scaler,dict(initial_sha256='fixture',activated_sha256='fixture')))
    for name in ('synchronize','reset_peak_memory_stats'):monkeypatch.setattr(torch.cuda,name,lambda *a:None)
    original=D.D.step
    def fail(*args):
        if args[-2]==12:raise RuntimeError('measured step sentinel')
        return original(*args)
    monkeypatch.setattr(D.D,'step',fail);before=matching._outer
    with pytest.raises(RuntimeError,match='measured step sentinel'):
        D.run_case({},torch.device('cpu'),0,1,'ordinary',D.X.Execution(backend='eager',cpu_test=True),out)
    row=json.loads((out/'world_1_rank_0_ordinary_failure.json').read_text())
    assert row['phase']=='measured' and len(row['history'])==12 and matching._outer is before
    assert all(int(v['step'])==12 for v in opt.inner.state.values()) and not row['authorizes_training']


@pytest.mark.parametrize('fault',[None,'model','optimizer','scaler'])
def test_final_state_health_catches_last_update_corruption(fault):
    from part_ev_fullscale.optimizer import Ranger
    base=torch.nn.Linear(3,2);opt=Ranger(base.parameters())
    base(torch.ones(2,3)).square().sum().backward();opt.step()
    scaler=SimpleNamespace(state_dict=lambda:{'scale':1.})
    if fault=='model':
        with torch.no_grad():next(base.parameters()).fill_(float('nan'))
    elif fault=='optimizer':opt.param_groups[0]['lr']=float('inf')
    elif fault=='scaler':scaler=SimpleNamespace(state_dict=lambda:{'scale':float('nan')})
    if fault:
        with pytest.raises(ValueError,match='Nonfinite final'):D.final_health(base,opt,scaler,torch.device('cpu'),1)
    else:assert D.final_health(base,opt,scaler,torch.device('cpu'),1)['passed']


@pytest.mark.parametrize('world',[2,4])
def test_factory_converts_all_normalization_and_preserves_initializer(world,monkeypatch):
    from part_ev_relational_template import model as M,runtime as R
    initial=M.build_model(trim=False,checkpointed=True)
    spec={'initial_parameter_sha256':{'candidate':R.parameter_digest(initial)}};del initial
    calls=[]
    def ddp(base,**kwargs):calls.append(kwargs);return base
    monkeypatch.setattr(torch.nn.parallel,'DistributedDataParallel',ddp)
    base,model,opt,scaler,identity=D.fresh(spec,torch.device('cpu'),world,'ordinary')
    norms=[m for m in base.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    assert norms and all(isinstance(m,torch.nn.SyncBatchNorm) for m in norms)
    assert calls==[dict(find_unused_parameters=False,gradient_as_bucket_view=True)] and model is base
    assert identity['initial_sha256']==spec['initial_parameter_sha256']['candidate']


def test_real_cpu_aot_local_gradient_qualification_all_309_parameters():
    from part_ev_relational_template import model as M,runtime as R,matching
    initial=M.build_model(trim=False,checkpointed=True)
    spec={'initial_parameter_sha256':{'candidate':R.parameter_digest(initial)}};del initial
    before=matching._outer;execution=D.X.Execution(backend='aot_eager',cpu_test=True)
    report=D.gradient_probe(spec,torch.device('cpu'),0,1,execution)
    assert report['passed'] and report['active_tensors']==309 and execution.graphs
    assert len(report['cases'])==4 and all(c['gradient_tensors']==309 for c in report['cases'])
    assert matching._outer is before and report['optimizer_updates']==0
