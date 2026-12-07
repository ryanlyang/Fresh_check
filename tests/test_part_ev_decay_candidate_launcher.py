from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import subprocess
import sys
import pytest
from part_ev_decay_candidate import protocol as P,submission as S
from part_ev_fullscale.protocol import file_lock
from scripts import submit_part_ev_decay_candidate as CLI


@pytest.fixture
def setup(tmp_path,monkeypatch):
    repo=tmp_path/'repo with spaces';repo.mkdir();(repo/'.gitignore').write_text('checkpoints/\n')
    for name in ('part_ev_decay_candidate/backend.py','scripts/run_part_ev_decay_candidate.py','sbatch/run_part_ev_decay_candidate.sh'):
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# controller\n')
    for args in (['init',str(repo)],['-C',str(repo),'add','.'],
        ['-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture']):
        subprocess.run(['git',*args],capture_output=True,check=True)
    donor=repo/'checkpoints/part_ev_decay_hypotheses/prepared';donor.mkdir(parents=True)
    (donor/'campaign.json').write_text('immutable prepared fixture')
    output=repo/'checkpoints/part_ev_decay_candidate/followup'
    pending=dict(benchmark=str(donor),repo=str(repo),legacy_science_sha256='frozen-science',summary_job='1351044')
    proposal=dict(schema=P.SCHEMA,platform='tigris',repo=str(repo),benchmark=str(donor),output=str(output),
        python=P.RESOURCES['python'],account='reu-aisocial',resources=P.RESOURCES,task=P.TASK,
        production_arms=['decay'],authorizes_control_training=False,reviewed=True,pending=pending,summary_job='1351044')
    launch=S.freeze(repo,output,proposal)
    spec=P.hashed(dict(production_arms=['decay'],authorizes_control_training=False,
        models=[dict(arm='decay',parameters=P.PARAMETERS,train_hours=200,evaluate_hours=3)]))
    backend=SimpleNamespace(S=SimpleNamespace(locks=lambda *a:nullcontext()),P=SimpleNamespace(file_lock=file_lock))
    calls=[];flags=dict(fail=False,ambiguous=False,wrong_summary=False,partition_limit='20-00:00:00')
    real=S.command
    def command(argv,**kwargs):
        if argv[0]=='sbatch':
            if '--test-only' in argv:
                if flags['fail']:raise subprocess.CalledProcessError(1,argv)
                return 'valid'
            calls.append(argv);return 'ambiguous' if flags['ambiguous'] else str(9000+len(calls))+';tigris'
        if argv[:3]==['scontrol','show','partition']:return 'State=UP MaxTime='+flags['partition_limit']
        if argv[:3]==['scontrol','show','job']:
            return ' '.join(['JobId=1351044','JobName='+('foreign' if flags['wrong_summary'] else 'evdh_tigris_summary'),
                'JobState=PENDING','Reason=Dependency','Dependency=afterany:1351043(unfulfilled)',
                'Partition=tigris','AllocNode:Sid=tigris:1375267','ReqNodeList=(null)',
                'NumTasks=1','CPUs/Task=2','ReqB:S:C:T=0:0:*:*','Socks/Node=*','CoreSpec=*',
                'Command='+str(donor/'source/sbatch/run_part_ev_decay_hypotheses.sh'),
                'SubmitLine=sbatch --parsable --partition=tigris --cpus-per-task=2 --export=ALL',
                'WorkDir='+str(repo),'StdOut='+str(donor/'logs/evdh_tigris_summary_1351044.out'),
                'KillOnInvalidDependent=Yes','TresPerTask=cpu=2'])
        if argv[0]=='squeue':return ''
        return real(argv,**kwargs)
    monkeypatch.setattr(S,'command',command);monkeypatch.setattr(P,'storage',lambda *a:0)
    old=shutil.which;monkeypatch.setattr(shutil,'which',lambda n:'/fake/'+n if n in ('sbatch','scontrol','squeue') else old(n))
    return repo,donor,output,launch,spec,backend,calls,flags


def test_attach_only_one_cpu_job_after_existing_summary_without_touching_donor(setup):
    _,donor,out,launch,_,backend,calls,_=setup;before=P.inventory(donor)
    result=S.attach(out,launch,backend)
    assert result['dependency']=='afterok:1351044' and len(calls)==1
    assert '--dependency=afterok:1351044' in calls[0] and '--time=30' in calls[0]
    assert '--mem=4G' in calls[0] and not any(a.startswith(('--gres','--signal')) for a in calls[0])
    assert calls[0][-1]=='dispatch' and P.inventory(donor)==before
    assert S.attach(out,launch,backend)['status']=='already_attached' and len(calls)==1
    assert not S.owner_path(launch).exists() and not (out/'production.json').exists()


def test_admitted_dispatch_only_decay_full_chain_and_native_owner_interlock(setup):
    repo,donor,out,launch,spec,backend,calls,_=setup;before=P.inventory(donor)
    result=S.dispatch(out,launch,spec,backend)
    assert set(result['jobs'])=={'train','evaluate','report'} and len(calls)==3
    assert '--gres=gpu:gh200:1' in calls[0] and '--time=12000' in calls[0]
    assert '--cpus-per-task=12' in calls[0] and '--mem=128G' in calls[0]
    assert '--gres=gpu:gh200:1' in calls[1] and '--time=180' in calls[1]
    assert '--dependency=afterok:9001' in calls[1] and '--dependency=afterok:9002' in calls[2]
    assert not any('control' in a for row in calls for a in row)
    assert P.inventory(donor)==before and not list((repo/'checkpoints').glob('native_lw_control_*'))
    assert P.read(S.owner_path(launch))['authorizes_control_training'] is False
    assert S.dispatch(out,launch,spec,backend)['status']=='already_submitted' and len(calls)==3


@pytest.mark.parametrize('phase',['dispatch','production'])
def test_live_limits_checked_before_material_write_or_submit(setup,phase):
    _,_,out,launch,spec,backend,calls,flags=setup;flags['fail']=True
    with pytest.raises(subprocess.CalledProcessError):
        S.attach(out,launch,backend) if phase=='dispatch' else S.dispatch(out,launch,spec,backend)
    assert not calls and not S.owner_path(launch).exists() and not (out/'production.json').exists()


def test_wrong_summary_rejected_without_submission(setup):
    _,_,out,launch,_,backend,calls,flags=setup;flags['wrong_summary']=True
    with pytest.raises(ValueError,match='Summary dependency'):S.attach(out,launch,backend)
    assert not calls


def test_reported_slurm_colon_and_slash_field_names_are_not_part_of_partition(setup):
    _,_,_,launch,_,_,_,_=setup
    # Regression: AllocNode:Sid used to become part of Partition's value,
    # rejecting the healthy pending summary before any sbatch submission.
    assert S.live_summary(launch) is None


@pytest.mark.parametrize('field,value',[
    ('JobId','999'),('Partition','sporc'),('Command','/foreign/worker.sh'),
    ('StdOut','/foreign/log.out'),('JobState','FAILED'),('JobState','CANCELLED'),
])
def test_compound_field_fix_keeps_required_identity_and_state_guards(setup,monkeypatch,field,value):
    _,_,out,launch,_,backend,calls,_=setup;original=S.command
    data=original(['scontrol','show','job','1351044','-o'])
    import re
    labels=list(re.finditer(r'(?:^|\s)([A-Za-z][A-Za-z0-9_:/]*)=',data))
    i=next(i for i,m in enumerate(labels) if m[1]==field)
    start,end=labels[i].end(),labels[i+1].start() if i+1<len(labels) else len(data)
    changed=data[:start]+value+data[end:]
    monkeypatch.setattr(S,'command',lambda argv,**kw:changed if argv[:3]==['scontrol','show','job'] else original(argv,**kw))
    with pytest.raises(ValueError,match='Summary dependency'):S.attach(out,launch,backend)
    assert not calls


def test_duplicate_slurm_identity_fields_are_still_rejected(setup,monkeypatch):
    _,_,_,launch,_,_,_,_=setup;original=S.command
    data=original(['scontrol','show','job','1351044','-o'])+' Partition=tigris'
    monkeypatch.setattr(S,'command',lambda *a,**k:data)
    with pytest.raises(ValueError,match='Duplicate Slurm'):S.live_summary(launch)


@pytest.mark.parametrize('phase',['attach','dispatch'])
def test_ambiguous_submission_never_blindly_retried(setup,phase):
    _,_,out,launch,spec,backend,calls,flags=setup;flags['ambiguous']=True
    def action():return S.attach(out,launch,backend) if phase=='attach' else S.dispatch(out,launch,spec,backend)
    with pytest.raises(ValueError,match='Ambiguous'):action()
    with pytest.raises(ValueError):action()
    assert len(calls)==1


def test_live_time_ceiling_never_clamps_recommendation(setup):
    _,_,out,launch,spec,backend,calls,flags=setup;flags['partition_limit']='5-00:00:00'
    with pytest.raises(ValueError,match='never clamp'):S.dispatch(out,launch,spec,backend)
    assert not calls and not (out/'production.json').exists()


@pytest.mark.parametrize('kind',['owner','production','journal'])
def test_existing_production_or_foreign_owner_blocks_duplicate(setup,kind):
    _,donor,out,launch,spec,backend,calls,_=setup
    if kind=='owner':P.write(S.owner_path(launch),dict(output='foreign'))
    else:(donor/('production.json' if kind=='production' else 'production_submissions.json')).write_text('{}')
    with pytest.raises(ValueError):S.dispatch(out,launch,spec,backend)
    assert not calls


def test_source_freeze_and_interpreter_spelling(setup,monkeypatch):
    repo,_,out,launch,_,_,_,_=setup
    assert P.load_launch(out)==launch
    (repo/'part_ev_decay_candidate/backend.py').write_text('later pull')
    assert P.load_launch(out)==launch
    (out/'source/part_ev_decay_candidate/backend.py').write_text('tampered')
    with pytest.raises(ValueError):P.load_launch(out)


def test_environment_has_no_distributed_overrides_and_shell_runs_one_process(setup,monkeypatch):
    for n in ('NCCL_DEBUG','TORCH_NCCL_ASYNC_ERROR_HANDLING','RANK','SBATCH_GRES','CUDA_VISIBLE_DEVICES'):
        monkeypatch.setenv(n,'bad')
    env=S.environment(sys.executable)
    assert not any(n.startswith(('NCCL_','TORCH_NCCL_','SLURM_','SBATCH_')) for n in env)
    assert 'RANK' not in env and 'CUDA_VISIBLE_DEVICES' not in env and env['OMP_NUM_THREADS']=='4'
    shell=(Path(__file__).resolve().parents[1]/'sbatch/run_part_ev_decay_candidate.sh').read_text()
    assert 'torch.distributed.run' not in shell and 'nproc_per_node' not in shell and 'ASYNC_ERROR' not in shell


def test_cli_requires_reviewed_candidate_only_attachment(setup,monkeypatch):
    repo,donor,out,_,_,_,_,_=setup;monkeypatch.setattr(CLI,'ROOT',repo)
    args=['--benchmark',str(donor),'--summary-job','1351044','--output',str(out.parent/'new')]
    assert CLI.parse(['--mode','plan',*args]).summary_job=='1351044'
    with pytest.raises(SystemExit):CLI.parse(['--mode','attach',*args])
    assert CLI.parse(['--mode','attach',*args,'--reviewed']).mode=='attach'
    with pytest.raises(SystemExit):CLI.parse(['--mode','attach',*args,'--reviewed','--arm','control'])
    with pytest.raises(SystemExit):CLI.parse(['--mode','attach',*args,'--reviewed','--summary-job','bad'])


@pytest.mark.parametrize('mode',['plan','attach'])
def test_public_launcher_inspects_prepared_not_future_benchmark_and_only_attaches(setup,monkeypatch,mode):
    repo,donor,old,launch,_,_,_,_=setup;monkeypatch.setattr(CLI,'ROOT',repo)
    monkeypatch.setattr(CLI,'platform',SimpleNamespace(system=lambda:'Linux',machine=lambda:'aarch64'))
    P.write(donor/'launch.json',P.hashed(dict(platform='tigris',resources=P.RESOURCES,python=sys.executable)))
    pending=dict(launch['pending'],account='reu-aisocial');commands=[];frozen=[]
    def command(argv,**kwargs):
        commands.append(argv);return json.dumps(pending if 'inspect' in argv else dict(status='attached'))
    monkeypatch.setattr(S,'command',command);monkeypatch.setattr(S,'freeze',lambda *a:frozen.append(a))
    args=CLI.parse(['--mode',mode,'--benchmark',str(donor),'--summary-job','1351044','--output',str(old.parent/'new'),
        *(['--reviewed'] if mode=='attach' else [])])
    CLI.launch(args)
    assert commands[0][0]==sys.executable and 'inspect' in commands[0] and '1351044' in commands[0]
    assert len(commands)==(1 if mode=='plan' else 2)
    if mode=='attach':
        assert '--phase' in commands[-1] and 'attach' in commands[-1] and 'dispatch' not in commands[-1]
        assert frozen[0][2]['authorizes_control_training'] is False


def test_no_control_or_unadmitted_gpu_request(setup):
    _,_,out,launch,spec,_,_,_=setup
    for phase in ('control','benchmark','prepare'):
        with pytest.raises(ValueError):S.request(out,launch,phase,spec=spec)
    with pytest.raises(ValueError):S.request(out,launch,'train')


def test_original_paired_dispatch_refuses_new_candidate_owner(setup,monkeypatch):
    _,donor,out,launch,spec,backend,calls,_=setup;S.dispatch(out,launch,spec,backend)
    from part_ev_decay_hypotheses import submission as original
    monkeypatch.setattr(original.P,'load_launch',lambda *a,**k:dict(launch,auto_production=False,control_mode='fresh'))
    monkeypatch.setattr(original.P,'production_spec',lambda *a:spec)
    monkeypatch.setattr(original,'science_hash',lambda:launch['pending']['legacy_science_sha256'])
    monkeypatch.setattr(original,'locks',lambda *a:nullcontext())
    with pytest.raises(ValueError,match='already owns'):original.dispatch(donor,reviewed=True)
    assert len(calls)==3
