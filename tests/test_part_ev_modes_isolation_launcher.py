import ast
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_modes_isolation import protocol as P
from scripts import submit_part_ev_modes_isolation as S
from tests.test_part_fullscale_launcher import BASH,shell_path


def hashed(path,row):
    result=dict(row,content_hash=P.digest(row));P.write_new(path,result);return result


@pytest.fixture
def campaign(tmp_path):
    root=tmp_path/'failed';source=root/'source';source.mkdir(parents=True)
    names={'part_ev_modes/'+n+'.py' for n in ('verification','model','runtime','config','head','protocol','active_probe','oracles','restart')}
    names|={'part_ev_screen/precision.py','part_ev_state_compare/model.py','part_ev_fullscale/checkpoint.py',
        'part_ev_state_speed/model.py','part_ev_message_study/model.py'}
    for name in names:
        path=source/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# donor source fixture\n')
    inventory={n:P.sha(source/n) for n in names};P.write_new(root/'source_manifest.json',inventory)
    env={'fixture':'same'}
    launch=hashed(root/'launch.json',dict(schema='part_ev_modes_v1',output=str(root),python=sys.executable,
        platform='sporc',source_sha256=P.digest(inventory),environment=env,
        resources=dict(gpus=2,gpu='a100',local_batch=256,batchnorm='SyncBatchNorm',machine='x86_64',threads=2)))
    hashed(root/'campaign.json',dict(schema='part_ev_modes_v1',launch_sha256=launch['content_hash'],
        source_sha256=P.digest(inventory),environment=env,parameters=dict(control=2327462,modes=2331303),
        active_probe_policy=dict(version='sporc_modes_active_restored_repeat_v1'),authorizes_training=False))
    hashed(root/'benchmark_failure.json',dict(complete=False,error='original active AMP parity failure'))
    directory=root/'active_probes/modes/amp';directory.mkdir(parents=True)
    for rank in (0,1):P.write_new(directory/f'probe_rank_{rank}.json',dict(rank=rank,world_size=2,amp=True,arm='modes',passed=False))
    return root


def fingerprints(root):return {str(p.relative_to(root)):P.sha(p) for p in root.rglob('*') if p.is_file()}


def test_plan_is_readonly_and_authenticates_both_rank_failures(campaign,tmp_path,capsys):
    before=fingerprints(tmp_path)
    S.launch(SimpleNamespace(mode='plan',campaign=campaign,output=tmp_path/'none',account='reu-aisocial',reviewed=False))
    assert fingerprints(tmp_path)==before and 'no optimizer updates' in capsys.readouterr().out
    path=campaign/'active_probes/modes/amp/probe_rank_1.json';row=P.read(path);row['passed']=True
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='both donor ranks'):P.donor(campaign)


def test_request_has_exactly_one_bounded_debug_allocation(tmp_path):
    cmd=S.request(tmp_path,'reu-aisocial')
    for arg in ('--partition=debug','--gres=gpu:a100:2','--time=01:00:00','--mem=128G','--cpus-per-task=8','--signal=B:USR1@300'):
        assert arg in cmd
    assert not any(a.startswith(('--array','--dependency')) for a in cmd)
    assert P.POLICY['optimizer_steps']==0 and not P.POLICY['changes_tolerances']


@pytest.mark.parametrize('text,allowed',[
    ('PartitionName=debug State=UP MaxTime=01:00:00',True),('PartitionName=debug State=UP MaxTime=UNLIMITED',True),
    ('PartitionName=debug State=DOWN MaxTime=01:00:00',False),('PartitionName=debug State=UP MaxTime=00:30:00',False),
    ('PartitionName=tier3 State=UP MaxTime=20-00:00:00',False)])
def test_partition_gate_never_falls_back_to_other_partition(monkeypatch,text,allowed):
    monkeypatch.setattr(S,'command',lambda *a,**k:text)
    if allowed:S.check_partition()
    else:
        with pytest.raises(ValueError):S.check_partition()


@pytest.fixture
def submission(tmp_path,campaign,monkeypatch):
    repo=tmp_path/'repo'
    for name in P.FILES:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(S.ROOT/name,path)
    subprocess.run(['git','init',str(repo)],capture_output=True,check=True)
    subprocess.run(['git','-C',str(repo),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(repo),'add','.'],capture_output=True,check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture'],capture_output=True,check=True)
    monkeypatch.setattr(S,'ROOT',repo);monkeypatch.setattr(S.platform,'system',lambda:'Linux')
    monkeypatch.setattr(S.platform,'machine',lambda:'x86_64');monkeypatch.setattr(S.shutil,'which',lambda n:'/tools/'+n)
    monkeypatch.setattr(S.shutil,'disk_usage',lambda p:SimpleNamespace(free=2**30))
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None))
    monkeypatch.setenv('SBATCH_GRES','bad');monkeypatch.setenv('SLURM_JOB_ID','old');monkeypatch.setenv('NCCL_DEBUG','bad')
    real=S.command;calls=[]
    def command(argv,**kwargs):
        if argv[0]=='scontrol':return 'PartitionName=debug State=UP MaxTime=01:00:00'
        if argv[0]=='sbatch':calls.append((argv,kwargs['env']));return 'validated' if '--test-only' in argv else '999;sporc'
        return real(argv,**kwargs)
    monkeypatch.setattr(S,'command',command)
    args=S.parse(['--mode','submit','--campaign',str(campaign),'--output',str(repo/'checkpoints/part_ev_modes_isolation/probe'),'--reviewed'])
    return args,calls


def test_freezing_submission_intent_and_no_donor_mutation(submission,campaign):
    args,calls=submission;before=fingerprints(campaign);S.launch(args)
    assert before==fingerprints(campaign) and len(calls)==2
    assert all(not any(k.startswith(('SLURM_','SBATCH_','NCCL_','TORCH_NCCL_')) for k in env) for _,env in calls)
    assert (args.output/'submitted_job_ids.tsv').read_text()=='diagnostic\t999\n'
    assert P.load_plan(args.output)['artifacts']==P.donor(campaign)[2]
    with pytest.raises(FileExistsError):S.launch(args)
    (args.output/'source/part_ev_modes_isolation/engine.py').write_text('# changed')
    with pytest.raises(ValueError,match='inventory'):P.load_plan(args.output)


def test_donor_probe_mutation_after_submission_is_detected(submission,campaign):
    args,_=submission;S.launch(args)
    path=campaign/'active_probes/modes/amp/probe_rank_0.json';row=P.read(path);row['modified']=True;path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='changed after'):P.load_plan(args.output)


@pytest.mark.parametrize('key',['authorizes_training','authorizes_benchmark_retry','changes_tolerances'])
def test_plan_cannot_claim_authorization_or_change_numerical_bounds(submission,key):
    args,_=submission;S.launch(args)
    path=args.output/'plan.json';row=P.read(path);row[key]=True
    row['content_hash']=P.digest({k:v for k,v in row.items() if k!='content_hash'});path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='policy'):P.load_plan(args.output)


def test_ambiguous_submission_blocks_duplicate_retry(submission,monkeypatch):
    args,_=submission;real=S.command
    monkeypatch.setattr(S,'command',lambda argv,**kw:'999;sporc\n1000' if argv[0]=='sbatch' and '--test-only' not in argv else real(argv,**kw))
    with pytest.raises(ValueError,match='Ambiguous'):S.launch(args)
    assert (args.output/'submission_intent.json').exists() and not (args.output/'submitted_job_ids.tsv').exists()
    with pytest.raises(FileExistsError):S.launch(args)


def test_low_storage_and_unreviewed_authority_never_submit(submission,monkeypatch):
    args,calls=submission;args.reviewed=False
    with pytest.raises(ValueError,match='reviewed'):S.launch(args)
    assert not args.output.exists() and not calls
    args.reviewed=True;monkeypatch.setattr(S.shutil,'disk_usage',lambda p:SimpleNamespace(free=1))
    with pytest.raises(OSError,match='512 MiB'):S.launch(args)
    assert not args.output.exists() and all('--test-only' in cmd for cmd,_ in calls)


def test_diagnostic_protocol_import_is_stdlib_only_and_files_have_pinned_syntax():
    snippet='from part_ev_modes_isolation import protocol; import sys; assert "torch" not in sys.modules; assert "part_ev_modes" not in sys.modules'
    subprocess.run([sys.executable,'-S','-B','-c',snippet],cwd=S.ROOT,capture_output=True,check=True)
    for name in P.FILES:
        if name.endswith('.py'):ast.parse((S.ROOT/name).read_text(encoding='utf-8'),feature_version=(3,9))
    if BASH:
        for name in ('run','submit'):
            subprocess.run([BASH,'-n',shell_path(S.ROOT/f'sbatch/{name}_part_ev_modes_isolation.sh')],check=True)
    body=(S.ROOT/'scripts/diagnose_part_ev_modes_isolation.py').read_text(encoding='utf-8')
    shell=(S.ROOT/'sbatch/run_part_ev_modes_isolation.sh').read_text(encoding='utf-8')
    assert body.index("sys.path.insert(0,str(campaign/'source'))")<body.index('from part_ev_modes import')
    assert 'donor.load_launch(campaign,worker=True)' in body and 'donor.torch_source_identity()' in body
    assert 'include_test' not in body and 'build_loader' not in body
    assert '--nproc-per-node=2' in shell and '--max-restarts=0' in shell and 'CUDA_VISIBLE_DEVICES=' not in shell
    assert 'scancel' not in body+shell and 'sbatch ' not in shell


def test_wrong_donor_runtime_and_nonfailed_benchmark_rejected(campaign):
    path=campaign/'launch.json';row=P.read(path);row['resources']['gpu']='gh200'
    row['content_hash']=P.digest({k:v for k,v in row.items() if k!='content_hash'});path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='two-A100'):P.donor(campaign)
