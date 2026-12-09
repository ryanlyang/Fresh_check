"""Fake scheduler/temp Git tests; no external submission or environment mutation."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_covariance_continuation import protocol as P
from scripts import submit_part_ev_covariance_continuation as S
from tests.test_part_fullscale_launcher import BASH,shell_path


def hashed(path,row):
    row=dict(row,content_hash=P.digest(row));P.write_new(path,row);return row


def fingerprints(root):return {p.relative_to(root).as_posix():P.sha(p) for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def campaign(tmp_path):
    root=tmp_path/'donor';source=root/'source'
    names=('part_ev_readouts_sporc/context.py','part_ev_readouts_sporc/runtime.py','part_ev_readouts_sporc/restart.py',
        'part_ev_readouts_sporc/benchmark.py','part_ev_covariance/head.py','part_ev_covariance/observations.py','part_ev_covariance/restart.py')
    for name in names:
        file=source/name;file.parent.mkdir(parents=True,exist_ok=True);file.write_text('# immutable frozen fixture\n')
    inventory={n:P.sha(source/n) for n in names};P.write_new(root/'source_manifest.json',inventory)
    env={'fixture':'unchanged'}
    launch=hashed(root/'launch.json',dict(schema='part_ev_readouts_sporc_v1',method='covariance',output=str(root),
        platform='sporc',python=sys.executable,source_sha256=P.digest(inventory),environment=env,
        resources=dict(machine='x86_64',gpus=2,gpu='a100',local_batch=256,workers=1,threads=2,batchnorm='SyncBatchNorm')))
    spec=hashed(root/'campaign.json',dict(schema=launch['schema'],method='covariance',launch_sha256=launch['content_hash'],
        source_sha256=P.digest(inventory),environment=env,parameters=dict(control=2327462,candidate=2450769),
        inventory={'splits':{'train':{},'val':{}}},authorizes_training=False))
    hashed(root/'benchmark.json',dict(complete=False,campaign_sha256=spec['content_hash'],source_sha256=spec['source_sha256']))
    return root


def test_donor_plan_is_readonly_and_refuses_source_changes(tmp_path,campaign,capsys):
    before=fingerprints(tmp_path)
    args=SimpleNamespace(mode='plan',campaign=campaign,output=tmp_path/'fresh',partition='tier3',account='reu-aisocial',reviewed=False)
    S.launch(args)
    assert before==fingerprints(tmp_path) and 'No production/admission' in capsys.readouterr().out
    (campaign/'source/part_ev_covariance/head.py').write_text('# changed')
    with pytest.raises(ValueError,match='inventory'):P.donor(campaign)


@pytest.mark.parametrize('field,value',(('gpus',1),('gpu','gh200'),('local_batch',512),('workers',2),('batchnorm','BatchNorm')))
def test_wrong_scientific_execution_is_rejected(campaign,field,value):
    path=campaign/'launch.json';row=P.read(path);row['resources'][field]=value
    row['content_hash']=P.digest({k:v for k,v in row.items() if k!='content_hash'});path.write_text(json.dumps(row))
    with pytest.raises(ValueError):P.donor(campaign)


def test_retained_probe_binding_detects_donor_mutation(tmp_path,campaign):
    path=campaign/'probes/actual_root_resume.pt';path.parent.mkdir();path.write_bytes(b'fixture-only')
    assert P.donor(campaign)[2]['probes/actual_root_resume.pt']==P.sha(path)
    path.unlink();assert 'probes/actual_root_resume.pt' not in P.donor(campaign)[2]


@pytest.mark.parametrize('partition',('tier3','debug'))
def test_one_short_two_a100_request_no_dispatch_or_production(partition,tmp_path):
    command=S.request(tmp_path,'reu-aisocial',partition)
    for item in ('--partition='+partition,'--gres=gpu:a100:2','--time=02:00:00','--mem=128G','--cpus-per-task=8','--no-requeue'):
        assert item in command
    assert not any(v.startswith(('--array','--dependency')) for v in command)
    assert all(P.POLICY[k] is False for k in ('authorizes_training','authorizes_benchmark_retry','changes_tolerances','changes_comparison_rules'))


@pytest.mark.parametrize('text,allowed',(('PartitionName=tier3 State=UP MaxTime=20-00:00:00',True),
    ('PartitionName=tier3 State=UP MaxTime=UNLIMITED',True),('PartitionName=debug State=UP MaxTime=01:00:00',False),
    ('PartitionName=tier3 State=DOWN MaxTime=01:00:00',False),('PartitionName=tier3 State=UP MaxTime=00:30:00',False)))
def test_requested_partition_check_never_silently_falls_back(text,allowed,monkeypatch):
    monkeypatch.setattr(S,'command',lambda *a,**kw:text)
    if allowed:S.check_partition()
    else:
        with pytest.raises(ValueError):S.check_partition()


@pytest.fixture
def submission(tmp_path,campaign,monkeypatch):
    repo=tmp_path/'repo'
    for name in P.FILES:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(S.ROOT/name,path)
    subprocess.run(['git','init',str(repo)],check=True,capture_output=True)
    subprocess.run(['git','-C',str(repo),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(repo),'add','.'],check=True,capture_output=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-m','fixture'],check=True,capture_output=True)
    monkeypatch.setattr(S,'ROOT',repo);monkeypatch.setattr(S.platform,'system',lambda:'Linux');monkeypatch.setattr(S.platform,'machine',lambda:'x86_64')
    monkeypatch.setattr(S.shutil,'which',lambda name:'/tools/'+name)
    monkeypatch.setattr(S.shutil,'disk_usage',lambda path:SimpleNamespace(free=3*2**30))
    monkeypatch.setitem(sys.modules,'fcntl',SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None))
    monkeypatch.setenv('SLURM_JOB_ID','old');monkeypatch.setenv('SBATCH_GRES','bad');monkeypatch.setenv('NCCL_DEBUG','bad')
    real=S.command;calls=[]
    def command(args,**kw):
        if args[0]=='scontrol':return 'PartitionName=tier3 State=UP MaxTime=20-00:00:00'
        if args[0]=='sbatch':calls.append((args,kw['env']));return 'test' if '--test-only' in args else '12345;sporc'
        return real(args,**kw)
    monkeypatch.setattr(S,'command',command)
    args=S.parse(['--mode','submit','--campaign',str(campaign),'--output',str(repo/'checkpoints/part_ev_covariance_continuation/probe'),'--reviewed'])
    return args,calls


def test_frozen_submit_and_duplicate_safety(submission,campaign):
    args,calls=submission;before=fingerprints(campaign);S.launch(args)
    assert before==fingerprints(campaign) and len(calls)==2
    assert all(not any(k.startswith(('SLURM_','SBATCH_','NCCL_','TORCH_NCCL_')) for k in env) for _,env in calls)
    assert P.load_plan(args.output)['artifacts']==P.donor(campaign)[2]
    assert (args.output/'submitted_job_ids.tsv').read_text()=='diagnostic\t12345\n'
    with pytest.raises(FileExistsError):S.launch(args)
    (args.output/'source/part_ev_covariance_continuation/engine.py').write_text('# altered')
    with pytest.raises(ValueError,match='inventory'):P.load_plan(args.output)


def test_ambiguous_submission_keeps_intent_and_refuses_blind_retry(submission,monkeypatch):
    args,calls=submission;real=S.command
    monkeypatch.setattr(S,'command',lambda cmd,**kw:'123\n124' if cmd[0]=='sbatch' and '--test-only' not in cmd else real(cmd,**kw))
    with pytest.raises(ValueError,match='Ambiguous'):S.launch(args)
    assert (args.output/'submission_intent.json').exists() and not (args.output/'submitted_job_ids.tsv').exists()
    with pytest.raises(FileExistsError):S.launch(args)


def test_reviewed_and_storage_checks_precede_submission(submission,monkeypatch):
    args,calls=submission;args.reviewed=False
    with pytest.raises(ValueError,match='reviewed'):S.launch(args)
    args.reviewed=True;monkeypatch.setattr(S.shutil,'disk_usage',lambda path:SimpleNamespace(free=1))
    with pytest.raises(OSError,match='free'):S.launch(args)
    assert not args.output.exists() and not any('--test-only' not in cmd for cmd,_ in calls)


def test_bounded_json_is_hashed_exclusive_and_never_silently_truncated(tmp_path,monkeypatch):
    P.write_result(tmp_path,'first.json',dict(ok=True));assert P.checked(tmp_path/'first.json')['ok']
    with pytest.raises(FileExistsError):P.write_result(tmp_path,'first.json',dict(ok=False))
    with pytest.raises(ValueError):P.write_result(tmp_path,'../outside.json',{})
    monkeypatch.setitem(P.POLICY,'json_file_budget_bytes',16)
    with pytest.raises(OSError,match='JSON budget'):P.write_result(tmp_path,'large.json',dict(values='x'*32))
    assert not (tmp_path/'large.json').exists() and not (tmp_path/'.writer.lock').exists()


@pytest.mark.skipif(not BASH,reason='Bash unavailable')
def test_shells_parse_and_only_launch_two_rank_diagnostic():
    for name in ('sbatch/run_part_ev_covariance_continuation.sh','sbatch/submit_part_ev_covariance_continuation.sh'):
        result=subprocess.run([BASH,'-n',shell_path(S.ROOT/name)],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    text=(S.ROOT/'sbatch/run_part_ev_covariance_continuation.sh').read_text()
    assert '--nproc-per-node=2' in text and '--max-restarts=0' in text
    assert 'EVREADOUTS_STOP_FILE="$EVCOV_CONTINUE_STOP_FILE"' in text
    assert 'submit_part_ev_readouts_sporc' not in text
