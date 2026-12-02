"""SPORC pipelines are additive, frozen, candidate-only and fail closed."""
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from part_ev_ideas_sporc.context import Context
from part_ev_ideas_sporc.config import REGISTRY
from scripts import submit_part_ev_ideas_sporc as CLI

@pytest.fixture(params=tuple(REGISTRY))
def setup(request,tmp_path,monkeypatch):
    ctx=Context(request.param);P,S,cfg=ctx.protocol,ctx.submission,ctx.config
    repo=tmp_path/'repository with spaces';repo.mkdir()
    (repo/'.gitignore').write_text('checkpoints/\n')
    for name in ('part_ev_ideas_sporc/model.py','scripts/run_part_ev_ideas_sporc.py','sbatch/run_part_ev_ideas_sporc.sh'):
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# fixture\n')
    for args in (['init',str(repo)],['-C',str(repo),'add','.'],
                 ['-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture']):
        subprocess.run(['git',*args],capture_output=True,check=True)
    output=repo/'checkpoints/part_ev_ideas_sporc/campaign';output.parent.mkdir(parents=True)
    proposal=dict(schema=cfg.SCHEMA,method=cfg.method,science_sha256=cfg.science_hash(),platform='sporc',
        output=str(output),repo=str(repo),python=sys.executable,data=str(tmp_path/'data'),account='reu-aisocial',
        resources=cfg.PLATFORMS['sporc'],tasks=cfg.TASKS,policy=cfg.POLICY,environment={},auto_production=True,
        production_arms=['candidate'],reservation_bytes=cfg.campaign_budget(),storage_policy=cfg.STORAGE_POLICY,
        max_train_hours=480,max_evaluate_hours=24)
    launch=S.freeze(repo,output,proposal);calls=[];state=dict(fail=False,ambiguous=False)
    real=S.command
    def command(argv,**kwargs):
        if argv[0]=='sbatch':
            if '--test-only' in argv:
                if state['fail']:raise subprocess.CalledProcessError(1,argv)
                return 'valid'
            calls.append((argv,kwargs))
            return 'unrecognized reply' if state['ambiguous'] else str(1000+len(calls))+';sporc'
        if argv[0]=='scontrol':return 'State=UP MaxTime=20-00:00:00'
        if argv[0]=='squeue':return ''
        return real(argv,**kwargs)
    monkeypatch.setattr(S,'command',command)
    old=shutil.which
    monkeypatch.setattr(shutil,'which',lambda n:'/fake/'+n if n in ('sbatch','scontrol','squeue') else old(n))
    return ctx,repo,output,launch,calls,state


def test_resources_and_only_candidate_authorized(setup):
    ctx,_,output,launch,_,_=setup;S=ctx.submission
    for phase,minutes in S.MINUTES.items():
        row=S.request(output,launch,phase)
        assert '--time='+str(minutes) in row and '--ntasks=1' in row
        assert ('--gres=gpu:a100:2' in row)==(phase=='benchmark')
        assert any(v.startswith('--signal=') for v in row)==(phase=='benchmark')
    plan=dict(models=[dict(arm=a,train_hours=200,evaluate_hours=3) for a in ctx.config.COUNTS])
    for phase,gpus in [('train',2),('evaluate',1)]:
        row=S.request(output,launch,phase,arm='candidate',plan=plan,dependency='afterok:123')
        assert '--dependency=afterok:123' in row and '--gres=gpu:a100:'+str(gpus) in row
        assert '--mem=128G' in row and '--signal=B:USR1@900' in row
        with pytest.raises(ValueError):S.request(output,launch,phase,arm='control',plan=plan)
    shell=(CLI.ROOT/'sbatch/run_part_ev_ideas_sporc.sh').read_text()
    assert '--standalone --nproc_per_node=2 --max_restarts=0' in shell
    assert '"\u0024{evideas_phase}" == benchmark || "\u0024{evideas_phase}" == train' in shell


def test_frozen_source_and_method_are_isolated(setup):
    ctx,repo,output,launch,_,_=setup;P=ctx.protocol
    assert P.load_launch(output)==launch
    (repo/'part_ev_ideas_sporc/model.py').write_text('later pull')
    P.verify_snapshot(output)
    (output/'source/part_ev_ideas_sporc/model.py').write_text('tampered')
    with pytest.raises(ValueError):P.verify_snapshot(output)


def test_foreign_method_cannot_open_frozen_campaign(setup):
    ctx,_,output,_,_,_=setup
    other=Context(next(m for m in REGISTRY if m!=ctx.config.method))
    with pytest.raises(ValueError):other.protocol.load_launch(output)


def test_unknown_submission_intent_never_retries(setup):
    ctx,_,output,launch,calls,state=setup;S,P=ctx.submission,ctx.protocol;state['ambiguous']=True
    with pytest.raises(ValueError):S.submit_one(output,launch,'prepare',prefix='pipeline')
    assert P.read(output/'pipeline_submissions.json')[0]['status']=='unknown'
    with pytest.raises(ValueError):S.submit_one(output,launch,'prepare',prefix='pipeline')
    assert len(calls)==1


def admitted(setup,monkeypatch):
    ctx,_,output,launch,calls,state=setup;P=ctx.protocol
    plan=P.hashed(dict(models=[dict(arm=a,train_hours=200,evaluate_hours=3) for a in ctx.config.COUNTS]))
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:launch)
    monkeypatch.setattr(P,'production_spec',lambda *a:plan)
    monkeypatch.setattr(P,'load_production',lambda *a,**kw:plan)
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:0)
    return plan


def test_exactly_one_training_and_idempotent_three_job_dispatch(setup,monkeypatch):
    ctx,repo,output,_,calls,_=setup;admitted(setup,monkeypatch);S=ctx.submission
    result=S.dispatch(output)
    assert len(calls)==3 and set(result['jobs'])=={'train_candidate','evaluate_candidate','report'}
    assert not any('--dependency=' in x for x in calls[0][0])
    assert '--dependency=afterok:1001' in calls[1][0] and '--dependency=afterok:1002' in calls[2][0]
    assert S.dispatch(output)['status']=='already_submitted' and len(calls)==3
    assert not (repo/'checkpoints/part_ev_rts_tigris').exists()
    assert not (repo/'checkpoints/part_ev_state_production').exists()
    assert not list((repo/'checkpoints').glob('native*'))


def test_failed_admission_or_limits_never_submits_production(setup,monkeypatch):
    ctx,_,output,_,calls,state=setup;admitted(setup,monkeypatch);P,S=ctx.protocol,ctx.submission
    original=P.production_spec
    monkeypatch.setattr(P,'production_spec',lambda *a:(_ for _ in ()).throw(ValueError('benchmark not admitted')))
    with pytest.raises(ValueError):S.dispatch(output)
    assert not calls and not (output/'production.json').exists()
    monkeypatch.setattr(P,'production_spec',original);state['fail']=True
    with pytest.raises(subprocess.CalledProcessError):S.dispatch(output)
    assert not calls and not (output/'production.json').exists()


def test_terminal_accounting_and_authenticated_latest_state_required_for_resume(setup,monkeypatch):
    ctx,_,output,_,calls,_=setup;admitted(setup,monkeypatch);S=ctx.submission
    S.dispatch(output)
    monkeypatch.setattr(S,'job_states',lambda jobs:{j:'RUNNING' for j in jobs})
    with pytest.raises(ValueError,match='still active'):S.resume(output,'candidate')
    assert len(calls)==3
    monkeypatch.setattr(S,'job_states',lambda jobs:{j:'CANCELLED' for j in jobs})
    seen=[];monkeypatch.setattr(S,'checkpoint_for_retry',lambda out,sp,arm:seen.append((out,arm)) or False)
    result=S.resume(output,'candidate')
    assert len(calls)==6 and seen==[(output,'candidate')] and result['restart']=='latest_complete_state'
    assert '--dependency=afterok:1004' in calls[-2][0] and '--dependency=afterok:1005' in calls[-1][0]
    with pytest.raises(ValueError):S.resume(output,'control')


def test_pipeline_dependencies(setup,monkeypatch):
    ctx,repo,_,_,calls,_=setup;S,P=ctx.submission,ctx.protocol
    monkeypatch.setattr(CLI,'ROOT',repo);monkeypatch.setattr(CLI,'Context',lambda name:ctx)
    monkeypatch.setattr(CLI.platform,'system',lambda:'Linux');monkeypatch.setattr(CLI.platform,'machine',lambda:'x86_64')
    real=S.command
    monkeypatch.setattr(S,'command',lambda argv,**kw:'{}' if '--phase' in argv and 'inspect' in argv else real(argv,**kw))
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:0)
    output=repo/'checkpoints/part_ev_ideas_sporc/second'
    args=CLI.parse(['--mode','pipeline','--model',ctx.config.method,'--output',str(output),
        '--python',sys.executable,'--data',str(repo/'data'),'--reviewed'])
    CLI.launch(args)
    assert [a[-1] for a,_ in calls]==['prepare','benchmark','summary','dispatch']
    assert '--dependency=afterok:1001' in calls[1][0]
    assert '--dependency=afterany:1002' in calls[2][0]
    assert '--dependency=afterok:1003' in calls[3][0]
    assert P.checked(output/'launch.json')['production_arms']==['candidate']


def test_plan_readonly_explicit_authority_no_control_options(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(CLI,'ROOT',tmp_path)
    for model in REGISTRY:
        output=tmp_path/'checkpoints/part_ev_ideas_sporc'/model
        args=['--mode','plan','--model',model,'--output',str(output)]
        CLI.launch(CLI.parse(args));assert not output.exists()
        assert '"full_trainings": 1' in capsys.readouterr().out
        for extra in (['--platform','tigris'],['--control-mode','fresh']):
            with pytest.raises(SystemExit):CLI.parse(args+extra)
        with pytest.raises(SystemExit):CLI.parse([*args[:1],'pipeline',*args[2:]])


def test_clean_environment_and_unclamped_live_limits(setup,monkeypatch):
    ctx,_,_,launch,_,_=setup;S=ctx.submission
    for key in ('NCCL_DEBUG','TORCH_NCCL_BLOCKING_WAIT','SLURM_JOB_ID','SBATCH_GRES','PYTHONPATH','RANK','WORLD_SIZE',
                'CUDA_VISIBLE_DEVICES','CUDA_LAUNCH_BLOCKING','NVIDIA_TF32_OVERRIDE','CUBLAS_WORKSPACE_CONFIG'):
        monkeypatch.setenv(key,'bad')
    env=S.environment(sys.executable,'sporc')
    assert not any(k.startswith(('NCCL_','TORCH_NCCL_','SLURM_','SBATCH_')) for k in env)
    assert not any(k in env for k in ('PYTHONPATH','RANK','CUDA_VISIBLE_DEVICES','CUDA_LAUNCH_BLOCKING','CUBLAS_WORKSPACE_CONFIG'))
    assert env['OMP_NUM_THREADS']=='2'
    monkeypatch.setattr(S,'command',lambda *a,**kw:'State=UP MaxTime=2-00:00:00')
    with pytest.raises(ValueError):S.check_partition(launch,200*60)

