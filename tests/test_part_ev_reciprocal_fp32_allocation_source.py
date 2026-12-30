"""Real Git freeze and cold archive-only plan/bootstrap; no GPU or Slurm."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import pytest
from part_ev_reciprocal_v2_fp32_sporc_allocation import source

ROOT=Path(__file__).resolve().parents[1]


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),'-c','user.name=Local test','-c','user.email=local@example.invalid',*args],text=True).strip()


def test_actual_git_freeze_preserves_admitted_files_and_rejects_missing_changed_dependencies(tmp_path):
    from part_ev_fullscale.protocol import digest,write_json
    from part_ev_reciprocal_v2_fp32_sporc import protocol as P
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init')
    for name in source.FILES:
        target=repo/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    git(repo,'add','.');git(repo,'commit','-m','synthetic independent allocation controller')
    out=repo/'checkpoints/part_ev_reciprocal_v2_fp32_sporc/admitted';out.mkdir(parents=True)
    for name in ('launch.json','benchmark.json','source_manifest.json'):(out/name).write_text('immutable synthetic old '+name)
    old_controller=out/'manual_allocation/source/five_day_marker.txt'
    old_controller.parent.mkdir(parents=True)
    old_controller.write_bytes(b'previous five-day authority remains unchanged')
    prior_104h=out/'manual_allocation_104h/source/previous_policy.txt'
    prior_104h.parent.mkdir(parents=True)
    prior_104h.write_bytes(b'previous 104-hour authority remains unchanged')
    original={p.name:p.read_bytes() for p in out.iterdir() if p.is_file()}
    p=SimpleNamespace(hashed=P.hashed,write=P.write,sync_directory=P.sync_directory,
        load_launch=lambda *a:{},check_storage=lambda *a,**kw:None)
    manifest=source.freeze(repo,out,p);assert source.verify(out)==manifest
    assert source.DIRECTORY=='manual_allocation_114h'
    assert old_controller.read_bytes()==b'previous five-day authority remains unchanged'
    assert prior_104h.read_bytes()==b'previous 104-hour authority remains unchanged'
    assert original=={name:(out/name).read_bytes() for name in original}
    assert source.freeze(repo,out,p)==manifest
    file=out/'manual_allocation_114h/source'/next(iter(sorted(source.FILES)));saved=file.read_bytes();file.write_bytes(saved+b'\nchanged')
    with pytest.raises(ValueError,match='Complete frozen'):source.verify(out)
    file.write_bytes(saved)
    # New freezing must refuse a dirty dependency before creating its namespace.
    owned=repo/'part_ev_reciprocal_v2_fp32_sporc_allocation/policy.py';owned.write_bytes(owned.read_bytes()+b'\n# changed')
    second=repo/'checkpoints/part_ev_reciprocal_v2_fp32_sporc/second';second.mkdir()
    with pytest.raises(ValueError,match='Commit/push/pull'):source.freeze(repo,second,p)
    assert not (second/'manual_allocation_114h').exists()
    git(repo,'checkout','--','part_ev_reciprocal_v2_fp32_sporc_allocation/policy.py')
    git(repo,'rm','part_ev_reciprocal_v2_fp32_sporc_allocation/README.md');git(repo,'commit','-m','synthetic missing dependency')
    with pytest.raises(ValueError,match='not committed'):source.freeze(repo,second,p)
    assert not (second/'manual_allocation_114h').exists()


def test_complete_old_snapshot_plus_separate_new_snapshot_cold_read_only_plan(tmp_path):
    from importlib import import_module
    c=import_module('part_ev_reciprocal_v2_fp32_sporc.context').context();P=c.protocol
    repo=tmp_path/'repo';out=repo/'checkpoints'/c.C.PACKAGE/'admitted';old=out/'source'
    names=set(P.SOURCE_FILES)|{p.relative_to(ROOT).as_posix() for package in P.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}
    for name in names:
        target=old/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    manifest=P.inventory(old);P.write(out/'source_manifest.json',manifest)
    launch=P.hashed(dict(schema=c.C.SCHEMA,science_sha256=c.C.science_hash(),output=str(out.resolve()),repo=str(repo.resolve()),
        platform='sporc',resources=c.C.PLATFORM,policy=c.C.POLICY,tasks=[c.C.TASK],source_sha256=P.digest(manifest),
        storage_policy='owned_remaining_plus_reserve_v1',allow_segmented=False,max_continuations=0,single_training_allocation=True,
        auto_production=False,max_train_hours=None,max_evaluate_hours=None,allocation_limit_hours=None,
        account='fixture',qos='fixture',qos_preflight={'qos':'fixture','account':'fixture'},python=sys.executable))
    P.write(out/'launch.json',launch);P.write(out/'summary.json',P.hashed(dict(passed=True,recommendation={'train_allocations_minutes':[13240]})))
    adapter=out/'manual_allocation_114h';files={}
    for name in source.FILES:
        target=adapter/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target);files[name]=source.sha(target)
    P.write(adapter/'snapshot.json',P.hashed(dict(commit='synthetic',files=files)))
    before={p.relative_to(out):source.sha(p) for p in out.rglob('*') if p.is_file()}
    entry=adapter/'source/scripts/submit_part_ev_reciprocal_v2_fp32_sporc_allocation.py'
    env=dict(os.environ,PYTHONPATH=str(adapter/'source'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    proc=subprocess.run([sys.executable,'-B',str(entry),'--mode','plan','--output',str(out)],cwd=tmp_path,env=env,text=True,capture_output=True)
    assert proc.returncode==0,proc.stdout+proc.stderr
    row=json.loads(proc.stdout);assert row['first_training_minutes']==6840 and row['submits_jobs'] is False
    assert row['recorded_recommendation']['train_allocations_minutes']==[13240]
    assert before=={p.relative_to(out):source.sha(p) for p in out.rglob('*') if p.is_file()}
    broken=old/'part_ev_reciprocal_v2_fp32_source/config.py';broken.write_bytes(broken.read_bytes()+b'\n# corrupted')
    proc=subprocess.run([sys.executable,'-B',str(entry),'--mode','plan','--output',str(out)],cwd=tmp_path,env=env,text=True,capture_output=True)
    assert proc.returncode!=0 and 'Original admitted reciprocal FP32 snapshot/location changed' in proc.stderr


def test_wrappers_have_linux_newlines_and_valid_bash_syntax():
    bash=shutil.which('bash') if os.name!='nt' else 'C:/Program Files/Git/bin/bash.exe'
    for name in ('run','submit'):
        p=ROOT/'sbatch'/(name+'_part_ev_reciprocal_v2_fp32_sporc_allocation.sh')
        assert b'\r' not in p.read_bytes()
        result=subprocess.run([bash,'-n',str(p)],text=True,capture_output=True)
        assert result.returncode==0,result.stdout+result.stderr
