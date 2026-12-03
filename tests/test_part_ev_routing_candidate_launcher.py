from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess
import sys
import pytest
from part_ev_routing_candidate import protocol as P,submission as S,backend as B
from scripts import submit_part_ev_routing_candidate as CLI
from part_ev_depth_routing import config as C
from part_ev_fullscale.protocol import file_lock


@pytest.fixture
def setup(tmp_path,monkeypatch):
    repo=tmp_path/'repo with spaces';repo.mkdir();(repo/'.gitignore').write_text('checkpoints/\n')
    for name in ('part_ev_routing_candidate/backend.py','scripts/run_part_ev_routing_candidate.py','sbatch/run_part_ev_routing_candidate.sh'):
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# frozen controller\n')
    for args in (['init',str(repo)],['-C',str(repo),'add','.'],
        ['-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture']):
        subprocess.run(['git',*args],capture_output=True,check=True)
    donor=repo/'checkpoints/part_ev_depth_routing/passed';donor.mkdir(parents=True)
    (donor/'benchmark.json').write_text('immutable fixture')
    output=repo/'checkpoints/part_ev_routing_candidate/routing'
    evidence=dict(benchmark=str(donor),repo=str(repo),legacy_science_sha256=C.science_hash(),
        candidate_recommendation=dict(arm='routing',parameters=P.PARAMETERS,train_hours=273,evaluate_hours=4))
    proposal=dict(schema=P.SCHEMA,platform='sporc',repo=str(repo),benchmark=str(donor),output=str(output),python=P.RESOURCES['python'],
        account='reu-aisocial',resources=P.RESOURCES,task=P.TASK,production_arms=['routing'],
        authorizes_control_training=False,reviewed=True,evidence=evidence)
    launch=S.freeze(repo,output,proposal);spec=P.hashed(dict(production_arms=['routing'],authorizes_control_training=False))
    backend=SimpleNamespace(S=SimpleNamespace(locks=lambda *a:nullcontext()),P=SimpleNamespace(file_lock=file_lock))
    calls=[];flags=dict(fail=False,ambiguous=False)
    real=S.command
    def command(argv,**kwargs):
        if argv[0]=='sbatch':
            if '--test-only' in argv:
                if flags['fail']:raise subprocess.CalledProcessError(1,argv)
                return 'valid'
            calls.append(argv)
            return 'unknown reply' if flags['ambiguous'] else str(1000+len(calls))+';sporc'
        if argv[0]=='scontrol':return 'State=UP MaxTime=20-00:00:00'
        if argv[0]=='squeue':return ''
        return real(argv,**kwargs)
    monkeypatch.setattr(S,'command',command);monkeypatch.setattr(P,'storage',lambda *a:0)
    old=shutil.which;monkeypatch.setattr(shutil,'which',lambda n:'/fake/'+n if n in ('sbatch','scontrol','squeue') else old(n))
    return repo,donor,output,launch,spec,backend,calls,flags


def test_dispatch_exactly_three_jobs_original_benchmark_unchanged(setup):
    repo,donor,out,launch,spec,backend,calls,_=setup
    before=P.inventory(donor);result=S.dispatch(out,launch,spec,backend)
    assert set(result['jobs'])=={'train','evaluate','report'} and len(calls)==3
    assert '--gres=gpu:a100:2' in calls[0] and '--time=16380' in calls[0]
    assert '--gres=gpu:a100:1' in calls[1] and '--time=240' in calls[1]
    assert '--dependency=afterok:1001' in calls[1] and '--dependency=afterok:1002' in calls[2]
    assert not any('control' in argument for row in calls for argument in row)
    assert P.inventory(donor)==before
    assert P.read(S.owner_path(launch))['authorizes_control_training'] is False
    assert not list((repo/'checkpoints').glob('native_lw_control_*'))
    assert S.dispatch(out,launch,spec,backend)['status']=='already_submitted' and len(calls)==3


def test_old_paired_dispatch_refuses_candidate_owner(setup,monkeypatch):
    _,donor,out,launch,spec,backend,calls,_=setup;S.dispatch(out,launch,spec,backend)
    from part_ev_depth_routing import submission as original,protocol as oldP
    legacy=dict(repo=launch['repo'],platform='sporc',auto_production=False)
    monkeypatch.setattr(oldP,'load_launch',lambda *a,**kw:legacy)
    monkeypatch.setattr(oldP,'production_spec',lambda *a:{})
    with pytest.raises(ValueError,match='Another production'):original.dispatch(donor,reviewed=True)
    assert len(calls)==3


@pytest.mark.parametrize('kind',['owner','production','journal'])
def test_existing_donor_production_or_owner_blocks_duplicate(setup,kind):
    _,donor,out,launch,spec,backend,calls,_=setup
    if kind=='owner':P.write(S.owner_path(launch),dict(output='another campaign'))
    else:(donor/('production.json' if kind=='production' else 'production_submissions.json')).write_text('{}')
    with pytest.raises(ValueError):S.dispatch(out,launch,spec,backend)
    assert not calls and not (out/'production.json').exists()


def test_live_limit_failure_before_any_owner_or_production_write(setup):
    _,_,out,launch,spec,backend,calls,flags=setup;flags['fail']=True
    with pytest.raises(subprocess.CalledProcessError):S.dispatch(out,launch,spec,backend)
    assert not calls and not S.owner_path(launch).exists() and not (out/'production.json').exists()


def test_ambiguous_and_partial_submissions_never_blindly_retried(setup):
    _,_,out,launch,spec,backend,calls,flags=setup;flags['ambiguous']=True
    with pytest.raises(ValueError):S.dispatch(out,launch,spec,backend)
    with pytest.raises(ValueError):S.dispatch(out,launch,spec,backend)
    assert len(calls)==1 and P.read(out/'production_submissions.json')[0]['status']=='unknown'


def test_source_freeze_and_authority_drift_detected(setup):
    repo,_,out,launch,_,_,_,_=setup
    assert P.load_launch(out)==launch
    (repo/'part_ev_routing_candidate/backend.py').write_text('later pull')
    assert P.load_launch(out)==launch
    (out/'source/part_ev_routing_candidate/backend.py').write_text('changed frozen controller')
    with pytest.raises(ValueError):P.load_launch(out)


def test_no_control_arm_or_benchmark_phase_and_no_cpu_early_signal(setup):
    _,_,out,launch,_,_,_,_=setup
    for phase in ('control','benchmark','prepare'):
        with pytest.raises(ValueError):S.request(out,launch,phase)
    assert '--signal=B:USR1@900' in S.request(out,launch,'train')
    assert not any(v.startswith(('--signal','--gres')) for v in S.request(out,launch,'report'))


def test_environment_and_cli_authority_scope(setup,monkeypatch):
    repo,donor,output,_,_,_,_,_=setup;monkeypatch.setattr(CLI,'ROOT',repo)
    args=['--mode','plan','--benchmark',str(donor),'--output',str(output.parent/'new')]
    assert CLI.parse(args).benchmark==donor
    with pytest.raises(SystemExit):CLI.parse(['--mode','submit',*args[2:]])
    with pytest.raises(SystemExit):CLI.parse(args+['--arm','control'])
    with pytest.raises(SystemExit):CLI.parse(['--mode','dispatch','--output',str(output)])
    assert CLI.parse(['--mode','dispatch','--output',str(output),'--reviewed']).mode=='dispatch'
    with pytest.raises(SystemExit):CLI.parse(args[:-1]+[str(donor)])
    monkeypatch.setenv('NCCL_DEBUG','bad');monkeypatch.setenv('RANK','bad');monkeypatch.setenv('SBATCH_GRES','bad')
    env=S.environment(sys.executable)
    assert not any(k.startswith(('NCCL_','SLURM_','SBATCH_')) for k in env)
    assert 'RANK' not in env


def test_recovery_requires_terminal_jobs_and_preserves_latest_checkpoint(setup,monkeypatch):
    _,_,out,launch,spec,backend,calls,_=setup;S.dispatch(out,launch,spec,backend)
    backend.S.job_states=lambda jobs:{j:'RUNNING' for j in jobs}
    engine=SimpleNamespace()
    with pytest.raises(ValueError,match='still active'):S.resume(out,launch,spec,backend,engine)
    backend.S.job_states=lambda jobs:{j:'CANCELLED' for j in jobs}
    result=S.resume(out,launch,spec,backend,engine)
    assert result['restart']=='latest_complete_state_not_best_weights' and len(calls)==6
    assert '--dependency=afterok:1004' in calls[4] and '--dependency=afterok:1005' in calls[5]


@pytest.mark.parametrize('mode',['plan','submit'])
def test_public_launch_inspects_without_benchmark_rerun_and_freezes_platform(setup,monkeypatch,mode):
    repo,donor,old,launch,_,_,_,_=setup
    monkeypatch.setattr(CLI,'ROOT',repo)
    monkeypatch.setattr(CLI,'platform',SimpleNamespace(system=lambda:'Linux',machine=lambda:'x86_64'))
    P.write(donor/'launch.json',P.hashed(dict(platform='sporc',resources=P.RESOURCES,python=sys.executable)))
    evidence=dict(launch['evidence'],account='reu-aisocial');commands=[];frozen=[]
    def command(argv,**kwargs):
        commands.append(argv)
        return __import__('json').dumps(evidence if 'inspect' in argv else {'status':'submitted'})
    monkeypatch.setattr(S,'command',command)
    monkeypatch.setattr(S,'freeze',lambda *a:frozen.append(a))
    output=old.parent/'new'
    args=CLI.parse(['--mode',mode,'--benchmark',str(donor),'--output',str(output),*(['--reviewed'] if mode=='submit' else [])])
    before=P.inventory(repo);CLI.launch(args)
    assert commands[0][0]==sys.executable and 'inspect' in commands[0]
    assert all('benchmark' not in argv and 'prepare' not in argv for argv in commands)
    assert P.inventory(repo)==before  # Both commands use controlled stubs; plan has no write calls.
    if mode=='plan':assert not frozen and len(commands)==1
    else:
        proposal=frozen[0][2]
        assert proposal['platform']=='sporc' and proposal['production_arms']==['routing']
        assert proposal['authorizes_control_training'] is False
        assert 'dispatch' in commands[1] and output/'source/scripts/run_part_ev_routing_candidate.py' in commands[1]


@pytest.mark.parametrize('field,value',[('platform','tigris'),('python','/foreign/python'),('production_arms',['control','routing']),('authorizes_control_training',True)])
def test_controller_rejects_rehashed_authority_or_runtime_drift(setup,field,value):
    _,_,output,launch,_,_,_,_=setup
    changed=dict(launch);changed.pop('content_hash');changed[field]=value
    P.write(output/'launch.json',P.hashed(changed))
    with pytest.raises(ValueError):P.load_launch(output)


def test_relevant_dirty_source_is_not_frozen(setup):
    repo,_,old,_,_,_,_,_=setup
    (repo/'part_ev_routing_candidate/backend.py').write_text('uncommitted code')
    output=old.parent/'fresh'
    with pytest.raises(ValueError,match='Commit/push/pull'):S.freeze(repo,output,{})
    assert not output.exists()


@pytest.mark.parametrize('name,allowed',[('python',True),('python3.10',True),('python3.11',False)])
def test_recorded_interpreter_alias_roundtrip_requires_same_resolved_executable(setup,monkeypatch,name,allowed):
    _,donor,output,launch,_,_,_,_=setup
    configured=Path(P.RESOURCES['python']);versioned=configured.with_name('python3.10')
    actual=Path(sys.executable).resolve();resolve=Path.resolve
    def resolved(path,*args,**kwargs):
        # Portable fixture for SPORC's real Conda symlink; no Windows symlink
        # privilege or change to any actual interpreter/environment is needed.
        if path in (configured,versioned):return actual
        return resolve(path,*args,**kwargs)
    monkeypatch.setattr(Path,'resolve',resolved)
    changed=dict(launch);changed.pop('content_hash');changed['python']=str(configured.with_name(name))
    P.write(output/'launch.json',P.hashed(changed));before=P.inventory(donor)
    if allowed:
        saved=P.load_launch(output)
        assert saved['python']==changed['python']  # Do not rewrite donor provenance.
        assert saved['resources']['python']==P.RESOURCES['python']
    else:
        with pytest.raises(ValueError):P.load_launch(output)
    assert P.inventory(donor)==before


@pytest.mark.parametrize('value',[None,'','/another/environment/bin/python'])
def test_missing_or_foreign_interpreter_is_not_an_alias(value):
    assert not P.interpreter_matches(value)
