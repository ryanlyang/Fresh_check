"""Real frozen imports and fake scheduler resource checks; no remote execution."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from part_ev_relational_template_gh200 import protocol as P,submission as S,config as C
from tests.test_part_ev_relational_template_gh200 import launch


def test_real_dependency_bundle_imports_without_live_checkout(tmp_path):
    root=Path(__file__).resolve().parents[1];source=tmp_path/'source';source.mkdir()
    for package in P.SOURCE_PACKAGES:
        for path in (root/package).rglob('*.py'):
            target=source/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    for name in P.SOURCE_FILES:
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/name,target)
    expected=P.inventory(source)
    code='''import sys,pathlib
from part_ev_relational_template_gh200.context import Context
from part_ev_relational_template_gh200 import protocol as P
c=Context()
for name in ('runtime','restart','engine','benchmark','precision','verification'):getattr(c,name)
m=c.model.build_model()
assert sum(p.numel() for p in m.parameters())==2358233
r=pathlib.Path.cwd().resolve()
for n,v in tuple(sys.modules.items()):
    if n.split('.')[0] in P.SOURCE_PACKAGES or n.startswith('scripts.'):
        if getattr(v,'__file__',None):assert pathlib.Path(v.__file__).resolve().is_relative_to(r),(n,v.__file__)
print('frozen compiled-two-node dependency closure passed; no data opened')
'''
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,'-B','-c',code],cwd=source,env=env,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'closure passed' in result.stdout and P.inventory(source)==expected


def test_clean_git_snapshot_binds_compiler_sources_and_cannot_overwrite(tmp_path):
    repo=tmp_path/'repo';repo.mkdir()
    for name in sorted(set(P.SOURCE_FILES)|S.REQUIRED_FILES):
        p=repo/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic snapshot bytes; never imported\n')
    subprocess.run(['git','init','-q',str(repo)],check=True,capture_output=True)
    subprocess.run(['git','-C',str(repo),'add','.'],check=True,capture_output=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Fixture','-c','user.email=fixture@example.invalid',
        'commit','-qm','Synthetic closure fixture'],check=True,capture_output=True)
    out=repo/'checkpoints/part_ev_relational_template_gh200/frozen';proposal=launch(out);proposal.pop('content_hash')
    result=S.freeze(repo,out,proposal)
    assert P.verify_snapshot(out)==result['source_sha256']
    names=P.inventory(out/'source')
    assert all('scripts/'+name in names for name in P.DIAGNOSTIC_HELPERS)
    assert 'part_ev_relational_template_gh200/execution.py' in names
    with pytest.raises(ValueError):S.freeze(repo,out,proposal)
    (out/'source/scripts/part_ev_relational_solver_execution.py').write_text('changed')
    with pytest.raises(ValueError,match='Frozen source'):P.verify_snapshot(out)


@pytest.mark.parametrize('frozen',[False,True])
def test_initial_preflight_tests_full_20day_request_without_production_authority(tmp_path,monkeypatch,frozen):
    output=tmp_path/'campaign';l=launch(output);calls=[]
    script=(output/'source' if frozen else tmp_path/'checkout')/'sbatch/run_part_ev_relational_template_gh200.sh'
    script.parent.mkdir(parents=True);script.write_text('#!/usr/bin/env bash\nexit 0\n')
    monkeypatch.setattr(S.shutil,'which',lambda name:'/fixture/'+name)
    def command(args,**kw):
        calls.append(args)
        if args[:4]==['scontrol','show','partition','tigris']:return 'State=UP MaxTime=20-00:00:00'
        if args[:2]==['sbatch','--test-only']:assert Path(args[-3]).is_file(),'Preflight launcher does not exist'
        return ''
    monkeypatch.setattr(S,'command',command)
    requests=[S.request(output,l,p,script=script) for p in ('prepare','benchmark','summary','dispatch')]
    original=[list(row) for row in requests]
    S.preflight(output,l,requests)
    tests=[a for a in calls if a[:2]==['sbatch','--test-only']]
    assert len(tests)==5
    assert any('--time=28800' in a and '--nodes=2' in a and '--gres=gpu:gh200:1' in a for a in tests)
    assert all(a[-3]==str(script) for a in tests) and requests==original
    assert tests[-1]==[a.replace('--time=150','--time=28800') for a in tests[1]]
    assert not any(a[0]=='sbatch' and '--test-only' not in a for a in calls)
    if not frozen:assert not output.exists()


def test_preflight_exposes_slurm_failure_and_stops_without_submitting(tmp_path,monkeypatch):
    l=launch(tmp_path);calls=[]
    monkeypatch.setattr(S.shutil,'which',lambda name:'/fixture/'+name)
    def command(args,**kw):
        calls.append(args)
        if args[:4]==['scontrol','show','partition','tigris']:return 'State=UP MaxTime=20-00:00:00'
        if args[0]=='sbatch':
            assert args[1]=='--test-only'
            raise subprocess.CalledProcessError(1,args,output='sbatch: error: request rejected by fixture QoS\n')
        return ''
    monkeypatch.setattr(S,'command',command)
    with pytest.raises(ValueError,match='request rejected by fixture QoS') as error:
        S.preflight(tmp_path,l,[S.request(tmp_path,l,'benchmark')])
    assert isinstance(error.value.__cause__,subprocess.CalledProcessError)
    assert sum(a[0]=='sbatch' for a in calls)==1


def test_default_proposal_cannot_choose_shorter_training(tmp_path,monkeypatch):
    from scripts import submit_part_ev_relational_template_gh200 as cli
    monkeypatch.setattr(cli,'ROOT',tmp_path)
    output=tmp_path/'checkpoints/part_ev_relational_template_gh200/proposal'
    a=cli.parse(['--mode','pipeline','--reviewed','--output',str(output)])
    row=cli.proposal(a,inspect_environment=False)
    assert row['allocation_limit_hours']==row['max_train_hours']==480
    assert row['production_walltime_minutes']==28800 and row['single_training_allocation']
    for option in ('--allocation-hours','--max-train-hours'):
        with pytest.raises(SystemExit):cli.parse(['--mode','plan','--output',str(output),option,'120'])


def test_runtime_compiler_identity_omits_nonrepeatable_probe_duration(monkeypatch):
    from part_ev_relational_template_gh200 import execution
    calls=[]
    def probe(env):
        calls.append(1)
        return dict(policy=execution.K.POLICY,compilers={'fixture':'no native compiler executed'},seconds=float(len(calls)))
    monkeypatch.setattr(execution.K,'probe',probe)
    a=P.runtime_environment();b=P.runtime_environment()
    assert a==b and a['host_compiler']==dict(policy=execution.K.POLICY,compilers={'fixture':'no native compiler executed'})
