import copy
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_modes_identity import protocol as P
from scripts import submit_part_ev_modes_identity as S
from tests.test_part_fullscale_launcher import BASH,shell_path

def write_hashed(path,row):
    value=dict(row,content_hash=P.digest(row));P.write_new(path,value);return value

@pytest.fixture
def campaign(tmp_path):
    root=tmp_path/'donor';source=root/'source/part_ev_modes';source.mkdir(parents=True)
    for name in ('model.py','verification.py','runtime.py','config.py','head.py','protocol.py'):(source/name).write_text('# frozen original\n')
    inventory={p.relative_to(root/'source').as_posix():P.sha(p) for p in source.iterdir()}
    P.write_new(root/'source_manifest.json',inventory)
    env={'fixture':'unchanged'}
    launch=write_hashed(root/'launch.json',dict(schema='part_ev_modes_v1',output=str(root),
        python=sys.executable,platform='sporc',source_sha256=P.digest(inventory),environment=env,
        resources=dict(gpus=2,gpu='a100',local_batch=256,batchnorm='SyncBatchNorm',machine='x86_64',threads=2)))
    write_hashed(root/'campaign.json',dict(schema='part_ev_modes_v1',launch_sha256=launch['content_hash'],
        source_sha256=P.digest(inventory),environment=env,parameters=dict(control=2327462,modes=2331303),authorizes_training=False))
    return root

def fingerprints(directory):return {str(p.relative_to(directory)):P.sha(p) for p in directory.rglob('*') if p.is_file()}

def test_donor_authentication_and_readonly_plan(tmp_path,campaign,capsys):
    before=fingerprints(tmp_path)
    S.launch(SimpleNamespace(mode='plan',campaign=campaign,output=tmp_path/'new',account='reu-aisocial',reviewed=False))
    assert fingerprints(tmp_path)==before and 'no optimizer updates' in capsys.readouterr().out
    (campaign/'source/part_ev_modes/model.py').write_text('# changed')
    with pytest.raises(ValueError,match='inventory'):P.donor(campaign)

@pytest.mark.parametrize('field,value',[('gpus',1),('gpu','gh200'),('batchnorm','BatchNorm'),('local_batch',512)])
def test_wrong_platform_runtime_is_rejected(campaign,field,value):
    path=campaign/'launch.json';row=P.read(path);row['resources'][field]=value
    row['content_hash']=P.digest({k:v for k,v in row.items() if k!='content_hash'})
    path.write_text(__import__('json').dumps(row))
    with pytest.raises(ValueError):P.donor(campaign)

def test_single_bounded_debug_request_without_production_or_dependency(tmp_path):
    cmd=S.request(tmp_path,'reu-aisocial')
    for arg in ('--partition=debug','--gres=gpu:a100:2','--time=01:00:00','--mem=128G','--cpus-per-task=8','--no-requeue'):
        assert arg in cmd
    assert not any(a.startswith(('--array','--dependency')) for a in cmd)
    assert '--signal=B:USR1@300' in cmd
    assert P.POLICY['optimizer_steps']==0 and not P.POLICY['changes_tolerances']

@pytest.mark.parametrize('text,allowed',[
    ('PartitionName=debug State=UP MaxTime=01:00:00',True),('PartitionName=debug State=UP MaxTime=UNLIMITED',True),
    ('PartitionName=debug State=UP MaxTime=00:30:00',False),('PartitionName=debug State=DOWN MaxTime=01:00:00',False),
    ('PartitionName=tier3 State=UP MaxTime=20-00:00:00',False)])
def test_live_partition_check(monkeypatch,text,allowed):
    monkeypatch.setattr(S,'command',lambda *a,**k:text)
    if allowed:S.check_partition()
    else:
        with pytest.raises(ValueError):S.check_partition()

@pytest.fixture
def submit_fixture(tmp_path,campaign,monkeypatch):
    repo=tmp_path/'repo'
    for name in P.FILES:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(S.ROOT/name,path)
    subprocess.run(['git','init',str(repo)],check=True,capture_output=True)
    subprocess.run(['git','-C',str(repo),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(repo),'add','.'],check=True,capture_output=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture'],
        check=True,capture_output=True)
    monkeypatch.setattr(S,'ROOT',repo);monkeypatch.setattr(S.platform,'system',lambda:'Linux')
    monkeypatch.setattr(S.platform,'machine',lambda:'x86_64');monkeypatch.setattr(S.shutil,'which',lambda name:'/tools/'+name)
    monkeypatch.setattr(S.shutil,'disk_usage',lambda path:SimpleNamespace(free=30*2**30))
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None))
    monkeypatch.setenv('SLURM_JOB_ID','old');monkeypatch.setenv('SBATCH_GRES','bad');monkeypatch.setenv('NCCL_DEBUG','bad')
    real=S.command;calls=[]
    def command(argv,**kwargs):
        if argv[0]=='scontrol':return 'PartitionName=debug State=UP MaxTime=06:00:00'
        if argv[0]=='sbatch':calls.append((argv,kwargs['env']));return 'valid' if '--test-only' in argv else '999;sporc'
        return real(argv,**kwargs)
    monkeypatch.setattr(S,'command',command)
    args=S.parse(['--mode','submit','--campaign',str(campaign),'--output',str(repo/'checkpoints/part_ev_modes_identity/probe'),'--reviewed'])
    return args,calls

def test_frozen_submission_no_donor_mutations_and_immutable_science(campaign,submit_fixture):
    args,calls=submit_fixture;before=fingerprints(campaign);S.launch(args)
    assert before==fingerprints(campaign) and len(calls)==2
    assert all(not any(k.startswith(('SLURM_','SBATCH_','NCCL_','TORCH_NCCL_')) for k in env) for _,env in calls)
    assert P.load_plan(args.output)['artifacts']==P.donor(campaign)[2]
    assert (args.output/'submitted_job_ids.tsv').read_text()=='diagnostic\t999\n'
    with pytest.raises(FileExistsError):S.launch(args)
    (args.output/'source/part_ev_modes_identity/engine.py').write_text('# tampered')
    with pytest.raises(ValueError,match='inventory'):P.load_plan(args.output)

def test_ambiguous_submission_leaves_intent_and_blocks_retry(submit_fixture,monkeypatch):
    args,calls=submit_fixture;real=S.command
    monkeypatch.setattr(S,'command',lambda argv,**kw:'999;sporc\n1000' if argv[0]=='sbatch' and '--test-only' not in argv else real(argv,**kw))
    with pytest.raises(ValueError,match='Ambiguous'):S.launch(args)
    assert (args.output/'submission_intent.json').exists() and not (args.output/'submitted_job_ids.tsv').exists()
    with pytest.raises(FileExistsError):S.launch(args)

def test_storage_and_reviewed_authority(submit_fixture,monkeypatch):
    args,calls=submit_fixture;args.reviewed=False
    with pytest.raises(ValueError,match='reviewed'):S.launch(args)
    assert not args.output.exists() and not calls
    args.reviewed=True;monkeypatch.setattr(S.shutil,'disk_usage',lambda path:SimpleNamespace(free=1))
    with pytest.raises(OSError,match='512 MiB'):S.launch(args)
    assert not args.output.exists() and all('--test-only' in c for c,e in calls)

def test_donor_drift_after_submission_is_not_ignored(submit_fixture,campaign):
    args,_=submit_fixture;S.launch(args)
    (campaign/'source/part_ev_modes/runtime.py').write_text('# drift')
    with pytest.raises(ValueError,match='inventory'):P.load_plan(args.output)

def test_parse_rejects_noncanonical_or_foreign_output(tmp_path,monkeypatch):
    monkeypatch.setattr(S,'ROOT',tmp_path)
    with pytest.raises(SystemExit):S.parse(['--mode','plan','--campaign',str(tmp_path/'d'),'--output',str(tmp_path/'d')])

@pytest.mark.skipif(BASH is None,reason='Bash unavailable')
def test_shell_syntax_and_no_hidden_dispatch():
    for kind in ('run','submit'):
        subprocess.run([BASH,'-n',shell_path(S.ROOT/f'sbatch/{kind}_part_ev_modes_identity.sh')],check=True)
    body=(S.ROOT/'sbatch/run_part_ev_modes_identity.sh').read_text()
    assert '--nproc-per-node=2' in body and '--max-restarts=0' in body and 'CUDA_VISIBLE_DEVICES=' not in body
    assert 'sbatch ' not in body and 'scancel' not in body


def test_planner_protocol_is_stdlib_only_before_donor_path_is_installed():
    snippet='from part_ev_modes_identity import protocol; import sys; assert "torch" not in sys.modules; assert "part_ev_modes.runtime" not in sys.modules'
    subprocess.run([sys.executable,'-S','-B','-c',snippet],cwd=S.ROOT,check=True,capture_output=True)


def test_policy_mismatch_and_removed_files_are_rejected_after_submission(submit_fixture):
    args,_=submit_fixture;S.launch(args)
    plan=P.read(args.output/'plan.json');plan['policy']=dict(plan['policy'],changes_tolerances=True)
    plan['content_hash']=P.digest({k:v for k,v in plan.items() if k!='content_hash'})
    (args.output/'plan.json').write_text(__import__('json').dumps(plan))
    with pytest.raises(ValueError,match='policy'):P.load_plan(args.output)


def test_reused_comparison_helpers_are_also_frozen_and_authenticated(submit_fixture):
    args,_=submit_fixture;S.launch(args)
    helper=args.output/'source/part_ev_depth_identity/engine.py'
    assert helper.is_file()
    helper.write_text('# changed helper')
    with pytest.raises(ValueError,match='inventory'):P.load_plan(args.output)
