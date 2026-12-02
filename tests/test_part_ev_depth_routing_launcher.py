from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from part_ev_depth_routing import protocol as P,submission as S
from part_ev_depth_routing.config import *
from scripts import submit_part_ev_depth_routing as CLI

@pytest.fixture
def setup(tmp_path,monkeypatch):
    repo=tmp_path/'repository with spaces';repo.mkdir()
    (repo/'.gitignore').write_text('checkpoints/\n')
    for name in ('part_ev_depth_routing/model.py','scripts/run_part_ev_depth_routing.py','sbatch/run_part_ev_depth_routing.sh'):
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# fixture\n')
    subprocess.run(['git','init',str(repo)],capture_output=True,check=True)
    subprocess.run(['git','-C',str(repo),'add','.'],capture_output=True,check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture'],capture_output=True,check=True)
    output=repo/'checkpoints/part_ev_depth_routing/campaign';output.parent.mkdir(parents=True)
    proposal=dict(schema=SCHEMA,science_sha256=science_hash(),platform='sporc',output=str(output),repo=str(repo),
        python=sys.executable,data=str(tmp_path/'data'),account='reu-aisocial',resources=PLATFORMS['sporc'],
        tasks=TASKS,policy=POLICY,environment={},auto_production=True,reservation_bytes=campaign_budget(),
        max_train_hours=480,max_evaluate_hours=24,control_mode='fresh',control_run=None)
    launch=S.freeze(repo,output,proposal);calls=[];state=dict(fail=False,ambiguous=False)
    real=S.command
    def command(argv,**kwargs):
        if argv[0]=='sbatch':
            if '--test-only' in argv:
                if state['fail']:raise subprocess.CalledProcessError(1,argv)
                return 'valid'
            calls.append((argv,kwargs))
            if state['ambiguous']:return 'unrecognized reply'
            return str(1000+len(calls))+';sporc'
        if argv[0]=='scontrol':return 'State=UP MaxTime=20-00:00:00'
        if argv[0]=='squeue':return ''
        return real(argv,**kwargs)
    monkeypatch.setattr(S,'command',command)
    old=shutil.which
    monkeypatch.setattr(shutil,'which',lambda n:'/fake/'+n if n in ('sbatch','scontrol','squeue') else old(n))
    return repo,output,launch,calls,state

def test_two_a100_resources_dependencies(tmp_path):
    launch=dict(platform='sporc',resources=PLATFORMS['sporc'],account='reu-aisocial')
    for phase,minutes in S.MINUTES.items():
        row=S.request(tmp_path,launch,phase)
        assert '--time='+str(minutes) in row and '--ntasks=1' in row
        assert ('--gres=gpu:a100:2' in row)==(phase=='benchmark')
        assert any(v.startswith('--signal=') for v in row)==(phase=='benchmark')
    row=S.request(tmp_path,launch,'benchmark')
    assert '--cpus-per-task=8' in row and '--mem=128G' in row
    plan=dict(models=[dict(arm=a,train_hours=200,evaluate_hours=3) for a in COUNTS])
    row=S.request(tmp_path,launch,'train',arm='routing',plan=plan,dependency='afterok:123')
    assert '--dependency=afterok:123' in row and '--gres=gpu:a100:2' in row
    assert '--signal=B:USR1@900' in row
    assert not any('array' in a for a in row)
    row=S.request(tmp_path,launch,'evaluate',arm='routing',plan=plan)
    assert '--gres=gpu:a100:1' in row and '--no-requeue' in row
    assert '--signal=B:USR1@900' in row
    shell=(Path(__file__).resolve().parents[1]/'sbatch/run_part_ev_depth_routing.sh').read_text()
    assert '--standalone --nproc_per_node=2 --max_restarts=0' in shell
    assert '"${evdr_phase}" == benchmark || "${evdr_phase}" == train' in shell

def test_source_freeze_isolated_and_drift_detected(setup):
    repo,output,launch,_,_=setup
    assert P.load_launch(output)==launch
    (repo/'part_ev_depth_routing/model.py').write_text('later pull')
    P.verify_snapshot(output)
    (output/'source/part_ev_depth_routing/model.py').write_text('tampered')
    with pytest.raises(ValueError):P.verify_snapshot(output)

def test_environment_no_nccl_slurm_or_foreign_python(monkeypatch):
    for k in ('NCCL_DEBUG','TORCH_NCCL_ASYNC_ERROR_HANDLING','PYTHONPATH','RANK','WORLD_SIZE','SBATCH_GRES','SLURM_JOB_ID','CUDA_VISIBLE_DEVICES',
        'CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','PYTORCH_CUDA_ALLOC_CONF','CUBLAS_WORKSPACE_CONFIG'):
        monkeypatch.setenv(k,'bad')
    env=S.environment(sys.executable,'sporc')
    assert not any(k.startswith(('NCCL_','TORCH_NCCL_','SLURM_','SBATCH_')) for k in env)
    assert not any(k in env for k in ('RANK','WORLD_SIZE','PYTHONPATH','CUDA_VISIBLE_DEVICES'))
    assert not any(k in env for k in ('CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE',
        'PYTORCH_CUDA_ALLOC_CONF','CUBLAS_WORKSPACE_CONFIG'))
    assert env['OMP_NUM_THREADS']=='2' and env['OPENBLAS_NUM_THREADS']=='1'

def test_unknown_sbatch_response_not_retried(setup):
    _,output,launch,calls,state=setup;state['ambiguous']=True
    with pytest.raises(ValueError):S.submit_one(output,launch,'prepare',prefix='pipeline')
    assert P.read(output/'pipeline_submissions.json')[0]['status']=='unknown'
    with pytest.raises(ValueError):S.submit_one(output,launch,'prepare',prefix='pipeline')
    assert len(calls)==1

@pytest.mark.parametrize('mode,jobs',[('fresh',5),('reuse',3)])
def test_dispatch_paired_or_reused_idempotent(setup,monkeypatch,mode,jobs):
    repo,output,launch,calls,state=setup;launch['control_mode']=mode
    plan=P.hashed(dict(models=[dict(arm=a,train_hours=200,evaluate_hours=3) for a in COUNTS],
        native_identity={'content_hash':'native'}))
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:0)
    result=S.dispatch(output);assert len(calls)==jobs and result['status']=='submitted'
    assert set(result['jobs'])==S.production_keys(launch)
    assert not any('--dependency=' in a for argv,_ in calls if 'train_' in argv[2] for a in argv)
    assert S.dispatch(output)['status']=='already_submitted' and len(calls)==jobs

def test_dispatch_never_writes_or_submits_on_failed_limits(setup,monkeypatch):
    _,output,launch,calls,state=setup;state['fail']=True
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:P.hashed(dict(models=[dict(arm=a,train_hours=200,evaluate_hours=3) for a in COUNTS])))
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:0)
    with pytest.raises(subprocess.CalledProcessError):S.dispatch(output)
    assert not calls and not (output/'production.json').exists()

def test_partial_chain_and_missing_accounting_block_recovery(setup,monkeypatch):
    _,output,launch,calls,_=setup
    S.submit_one(output,launch,'train',prefix='production',arm='routing',plan=dict(models=[dict(arm='routing',train_hours=200)]))
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:{})
    with pytest.raises(ValueError,match='Partial'):S.dispatch(output)
    monkeypatch.setattr(S,'command',lambda *a,**k:'')
    with pytest.raises(ValueError,match='Accounting incomplete'):S.job_states({'1001'})

def test_cli_authority_control_explicit_and_plan_read_only(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    output=tmp_path/'checkpoints/part_ev_depth_routing/new'
    args=['--mode','plan','--platform','sporc','--output',str(output)]
    with pytest.raises(SystemExit):CLI.parse(args)
    a=CLI.parse(args+['--control-mode','fresh']);CLI.launch(a)
    assert not output.exists() and '"full_trainings": 2' in capsys.readouterr().out
    with pytest.raises(SystemExit):CLI.parse([*args[:1],'pipeline',*args[2:],'--control-mode','fresh'])
    with pytest.raises(SystemExit):CLI.parse(args+['--control-mode','reuse'])
    with pytest.raises(SystemExit):CLI.parse(args+['--control-mode','fresh','--platform','tigris'])

def test_live_partition_limit_never_clamped(setup,monkeypatch):
    _,_,launch,_,_=setup
    monkeypatch.setattr(S,'command',lambda *a,**k:'State=UP MaxTime=2-00:00:00')
    with pytest.raises(ValueError):S.check_partition(launch,60*200)

def test_pipeline_prepare_benchmark_afterany_summary_afterok_dispatch(setup,monkeypatch):
    repo,_,_,calls,_=setup
    monkeypatch.setattr(CLI,'ROOT',repo)
    monkeypatch.setattr(CLI.platform,'system',lambda:'Linux')
    monkeypatch.setattr(CLI.platform,'machine',lambda:'x86_64')
    real=S.command
    def command(argv,**kw):
        if '--phase' in argv and 'inspect' in argv:return '{}'
        return real(argv,**kw)
    monkeypatch.setattr(S,'command',command);monkeypatch.setattr(P,'check_storage',lambda *a,**kw:0)
    output=repo/'checkpoints/part_ev_depth_routing/second'
    args=CLI.parse(['--mode','pipeline','--platform','sporc','--output',str(output),
        '--control-mode','fresh','--python',sys.executable,'--data',str(repo/'data'),'--reviewed'])
    CLI.launch(args)
    assert [a[-1] for a,_ in calls]==['prepare','benchmark','summary','dispatch']
    assert '--dependency=afterok:1001' in calls[1][0]
    assert '--dependency=afterany:1002' in calls[2][0]
    assert '--dependency=afterok:1003' in calls[3][0]
    assert P.checked(output/'launch.json')['auto_production'] is True

def test_explicit_resume_requires_terminal_accounting_and_continues_latest_state(setup,monkeypatch):
    _,output,launch,calls,_=setup
    plan=P.hashed(dict(models=[dict(arm=a,train_hours=200,evaluate_hours=3) for a in COUNTS],
        native_identity={'content_hash':'native'}))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:plan)
    monkeypatch.setattr(P,'load_production',lambda *a,**kw:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:0)
    S.dispatch(output)
    monkeypatch.setattr(S,'job_states',lambda jobs:{j:'RUNNING' for j in jobs})
    with pytest.raises(ValueError,match='still active'):S.resume(output,'routing')
    assert len(calls)==5
    monkeypatch.setattr(S,'job_states',lambda jobs:{j:'CANCELLED' for j in jobs})
    seen=[]
    monkeypatch.setattr(S,'checkpoint_for_retry',lambda out,sp,arm:seen.append((out,arm)) or False)
    result=S.resume(output,'routing')
    assert result['restart']=='latest_complete_state' and seen==[(output,'routing')]
    assert len(calls)==8 and set(result['jobs'])=={'train_routing','evaluate_routing','report'}
    assert '--dependency=afterok:1007:1002' in calls[-1][0] # both new and other-arm evaluators
