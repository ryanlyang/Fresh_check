"""CPU/fake-Slurm verification only; no A100 qualification or recovery admission."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import subprocess
import sys
import pytest
import torch
from scripts import diagnose_part_ev_relational_loader as D
from scripts import submit_part_ev_relational_loader_diagnostic as S
from part_ev_relational_compiled_sporc import loaders as L
from part_ev_relational_compiled_sporc.context import Context
from tests.test_part_ev_relational_prefix_diagnostic import fixture as prefix_fixture
from tests.test_part_ev_relational_compiled_sporc_loaders import fake_loader
from tests.test_part_ev_particle_field_benchmark import synthetic_root


class Calls:
    def all_call(self,action,world):return action()
    def root_call(self,action,rank,world):
        if rank:return None
        with ThreadPoolExecutor(max_workers=1) as executor:return executor.submit(action).result()


def saved_campaign(tmp_path):
    root,base=prefix_fixture(tmp_path);P=S.P;launch=base['launch'];prepared=P.checked(root/'campaign.json')
    P.write(root/'benchmark.json',P.hashed(dict(fixture='metadata only; not benchmark evidence')))
    plan=P.hashed(dict(schema=launch['schema'],authorizes_training=True,launch_sha256=launch['content_hash'],
        campaign_sha256=prepared['content_hash'],source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],
        benchmark_sha256=P.sha(root/'benchmark.json'),tasks=[dict(seed=101,architecture='candidate',run_id='CPU_FIXTURE')]))
    P.write(root/'production.json',plan);P.write(root/'production/campaign.json',plan)
    run=root/'production/runs/CPU_FIXTURE/seed_101';refs=[]
    for i in range(1,16):
        path=run/f'validation/check_{i:02d}.json';P.write(path,P.hashed(dict(fixture=True,check=i)))
        refs.append(dict(file=f'validation/check_{i:02d}.json',sha256=P.sha(path)))
    selected=run/'selected/check_14.pt';selected.parent.mkdir();selected.write_bytes(b'opaque synthetic selected bytes')
    state=dict(step=300000,validated_checks=15,phase='train',checks=refs,best_file='selected/check_14.pt',best_checkpoint_sha256=P.sha(selected))
    entries=[]
    for i in (331,332):
        path=run/f'restart/state_{i:08d}.pt';path.parent.mkdir(exist_ok=True);path.write_bytes(b'opaque checkpoint fixture '+str(i).encode())
        entries.append(dict(file=path.relative_to(run).as_posix(),state=deepcopy(state),sha256=P.sha(path)))
    P.write(run/'restart_index.json',P.hashed(dict(campaign=plan['content_hash'],latest=entries[1],previous=entries[0])))
    P.write(run/'loader_failure.json',P.hashed(dict(production_sha256=plan['content_hash'],requires_review=True,
        error='Worker shutdown did not produce clean zero exits and a stopped pin thread')))
    P.write(root/'production_submissions.json',[dict(status='recorded',job='22267877',phase='train_000')])
    return root,run


def tree_hashes(root):return {p.relative_to(root).as_posix():S.P.sha(p) for p in root.rglob('*') if p.is_file()}


def test_preview_authenticates_saved_bytes_without_writing_or_submitting(tmp_path,monkeypatch,capsys):
    old,run=saved_campaign(tmp_path);before=tree_hashes(old);monkeypatch.setattr(S,'ROOT',tmp_path)
    monkeypatch.setattr(S,'environment',lambda *a:pytest.fail('Preview imported worker environment'))
    out=tmp_path/'diagnostics/loader'
    assert S.main(['--campaign',str(old),'--output',str(out)])==0
    assert not out.exists() and before==tree_hashes(old)
    row=json.loads(capsys.readouterr().out)
    assert row['declaration']['model_updates']==0 and row['declaration']['authorizes_training'] is False
    assert row['declaration']['checkpoint_payloads_deserialized'] is False
    assert '--time=45' in row['request'] and '--gres=gpu:a100:2' in row['request']


@pytest.mark.parametrize('fault',['payload','selected','validation','source','missing_failure','health','complete','boundary','unknown_job','wrong_job'])
def test_changed_saved_state_or_other_failure_cannot_be_diagnosed_as_original(tmp_path,fault):
    old,run=saved_campaign(tmp_path);P=S.P;S.authenticate(old)
    if fault=='payload':(run/'restart/state_00000332.pt').write_bytes(b'changed')
    if fault=='selected':(run/'selected/check_14.pt').write_bytes(b'changed')
    if fault=='validation':(run/'validation/check_01.json').write_bytes(b'changed')
    if fault=='source':(old/'source/fixture.py').write_bytes(b'changed')
    if fault=='missing_failure':(run/'loader_failure.json').unlink()
    if fault in ('health','complete'):P.write(run/('health_failure.json' if fault=='health' else 'training_complete.json'),{})
    if fault=='boundary':
        row=P.checked(run/'restart_index.json');row.pop('content_hash');row['latest']['state']['step']=301000
        P.write(run/'restart_index.json',P.hashed(row))
    if fault in ('unknown_job','wrong_job'):
        P.write(old/'production_submissions.json',[dict(status='unknown' if fault=='unknown_job' else 'recorded',
            job='22267877' if fault=='unknown_job' else '22267878',phase='train_000')])
    with pytest.raises((ValueError,OSError)):S.authenticate(old)


def test_frozen_bundle_and_wrapper_are_complete_and_old_campaign_is_unchanged(tmp_path,monkeypatch):
    old,run=saved_campaign(tmp_path);identity=S.authenticate(old);before=tree_hashes(old);out=tmp_path/'diagnostics/loader'
    bound=S.freeze(out,identity);assert S.validate_bundle(out,identity)==bound
    assert set(bound['sources_sha256'])==set(S.FILES)|{'worker.sh'}
    assert before==tree_hashes(old)
    wrapper=(out/'worker.sh').read_bytes()
    assert b'\r\n' not in wrapper and b'--nproc_per_node=2' in wrapper and b'--max_restarts=0' in wrapper
    assert b'sha256sum --quiet -c diagnostic.sha256' in wrapper
    (out/'diagnose_part_ev_relational_loader.py').write_bytes(b'changed')
    with pytest.raises(ValueError,match='source changed'):S.validate_bundle(out,identity)


@pytest.mark.parametrize('answer',['22280000;sporc','unknown',None])
def test_submission_intent_is_durable_and_never_creates_production_or_retries(tmp_path,answer):
    old,run=saved_campaign(tmp_path);identity=S.authenticate(old);before=tree_hashes(old);out=tmp_path/'diagnostics/loader'
    S.freeze(out,identity);calls=[]
    def command(argv,**kw):
        calls.append(argv)
        if answer is None:raise subprocess.TimeoutExpired(argv,1)
        return answer
    fake=SimpleNamespace(command=command)
    if answer=='22280000;sporc':assert S.submit(out,identity,fake,{})['job_id']=='22280000'
    else:
        with pytest.raises((ValueError,subprocess.TimeoutExpired)):S.submit(out,identity,fake,{})
        assert S.P.checked(out/'submission.json')['status']=='unknown'
    with pytest.raises(ValueError,match='intent'):S.submit(out,identity,fake,{})
    assert len(calls)==1 and before==tree_hashes(old)


def test_original_cleanup_failure_locals_survive_and_late_clean_exit_does_not_pass(monkeypatch):
    loader,worker=fake_loader();original=L.shutdown_loader;calls=[]
    def release(value):value._iterator=None
    monkeypatch.setattr(L,'native_shutdown',release)
    def is_alive():
        calls.append(1)
        if len(calls)>=2:worker.exitcode=0
        return worker.exitcode is None
    worker.is_alive=is_alive
    row=D.close_observed(L,{'train':loader},Calls(),1,observe_seconds=0)
    assert row['exact_cleanup_passed'] is False and row['post_check_observation']['all_clean'] is True
    failure=row['exact_local_rows'][0]['exact_failure_locals']
    assert failure['rows']==[dict(pid=worker.pid,alive=True,exitcode=None)] and failure['pin_alive'] is False
    assert row['original_function_restored'] and L.shutdown_loader is original


@pytest.mark.parametrize('fault',['aborted','pin'])
def test_abnormal_worker_or_live_pin_stays_failed_and_preserves_original_function(monkeypatch,fault):
    loader,worker=fake_loader(fault);original=L.shutdown_loader
    def release(value):worker.exitcode=-6 if fault=='aborted' else 0;value._iterator=None
    monkeypatch.setattr(L,'native_shutdown',release)
    row=D.close_observed(L,{'train':loader},Calls(),1,observe_seconds=0)
    assert not row['exact_cleanup_passed'] and not row['post_check_observation']['all_clean']
    assert L.shutdown_loader is original and row['exact_local_rows'][0]['error']


def test_actual_generated_root_cycle_runs_frozen_cleanup_and_preserves_streams(synthetic_root,monkeypatch):
    ctx=Context();R=ctx.runtime;calls=Calls();events=[];original=L.shutdown_loader
    monkeypatch.setattr(R,'root_call',calls.root_call)
    rows=[D.run_cycle(ctx,L,dict(inventory=synthetic_root),torch.device('cpu'),0,1,
        lambda stage,**extra:events.append((stage,extra)),train_batches=3,validation_batches=4,idle_seconds=0,observe_seconds=0)
        for _ in range(2)]
    assert rows[0]['streams']==rows[1]['streams']
    for row in rows:
        assert row['passed'] and row['cleanup']['original_function_restored']
        assert row['streams']['train']['consumed']==3 and row['streams']['val']['consumed']==4
        assert row['logical_cursors_exact'] and row['private_generators_exact'] and row['parent_torch_rng_exact']
        assert row['cleanup']['post_check_observation']['all_clean']
    assert L.shutdown_loader is original and any(s=='before_exact_cleanup' for s,v in events)


def test_cli_help_uses_standard_library_and_wrapper_has_valid_bash_syntax(tmp_path):
    for name in S.FILES[:2]:
        result=subprocess.run([sys.executable,'-B','-S',str(S.ROOT/'scripts'/name),'--help'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    from tests.test_part_ev_particle_field_wrappers import BASH,unix
    if BASH:
        old,run=saved_campaign(tmp_path);identity=S.authenticate(old);out=tmp_path/'diagnostic';S.freeze(out,identity)
        result=subprocess.run([BASH,'-n',unix(out/'worker.sh')],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
