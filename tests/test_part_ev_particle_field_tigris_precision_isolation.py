"""Submission logic fixtures are explicitly not GH200 execution evidence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from scripts import submit_part_ev_particle_field_tigris_precision_isolation as L


def campaign(tmp_path, monkeypatch, *, files=False):
    live = L.ROOT; root = tmp_path/'repo'; old = root/'checkpoints/part_ev_particle_field/old'; source = old/'source'
    (source/'part_ev_particle_field').mkdir(parents=True)
    (source/'part_ev_particle_field/model.py').write_text('# Metadata fixture only, not executed\n')
    L.P.write(old/'source_manifest.json', L.P.inventory(source))
    launch = L.P.hashed(dict(python='/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python',
        account='reu-aisocial', source_sha256=L.P.verify_snapshot(old), platform='tigris',
        environment={'fixture': 'not an actual runtime'}, resources=dict(machine='aarch64', gpu='gh200', gpus=1)))
    L.P.write(old/'launch.json', launch)
    if files:
        (root/'scripts').mkdir()
        for name in L.FILES: shutil.copyfile(live/'scripts'/name, root/'scripts'/name)
        (root/L.NOTE).parent.mkdir(parents=True)
        shutil.copyfile(live/L.NOTE, root/L.NOTE)
    monkeypatch.setattr(L, 'ROOT', root)
    return root, old, launch


def test_preview_is_read_only_torch_free_and_one_gh200(tmp_path, monkeypatch, capsys):
    root, old, launch = campaign(tmp_path, monkeypatch); output = root/'diagnostics/new'
    monkeypatch.setattr(L.S, 'command', lambda *a, **kw: pytest.fail('No scheduler during preview'))
    assert L.main(['--campaign', str(old), '--output', str(output)]) == 0 and not output.exists()
    preview = json.loads(capsys.readouterr().out)
    assert preview['preview_only'] and not preview['authorizes_training']
    assert len(preview['declaration']['profiles']) == 4 and len(preview['declaration']['cases']) == 16
    request = L.request(output, launch)
    assert all(v in request for v in ('--partition=tigris', '--gres=gpu:gh200:1', '--time=30', '--mem=128G', '--cpus-per-task=12'))
    assert not any('dependency' in v or 'production' in v or 'train' in v for v in request)


@pytest.mark.parametrize('response', ['1435001;tigris', 'ambiguous', '1435001\n1435002'])
def test_one_submission_durable_unknown_and_complete_frozen_suite(tmp_path, monkeypatch, response):
    root, old, launch = campaign(tmp_path, monkeypatch, files=True); output = root/'diagnostics/new'; calls = []
    before = {p.relative_to(old).as_posix(): L.P.sha(p) for p in old.rglob('*') if p.is_file()}
    monkeypatch.setattr(L.platform, 'system', lambda: 'Linux'); monkeypatch.setattr(L.platform, 'machine', lambda: 'aarch64')
    def preflight(directory, saved, requests):
        assert directory == output and saved == launch and requests == [L.request(output, launch)]
        assert not (output/'submission_intent.json').exists()
        calls.append('preflight')
    def submit(argv, **kw):
        assert L.P.read(output/'submission_intent.json')['status'] == 'unknown'
        assert kw['env']['PYTHONPATH'] == str(old/'source')
        assert not any(k.startswith(('SBATCH_', 'SLURM_')) for k in kw['env'])
        calls.append(argv); return response
    monkeypatch.setattr(L.S, 'preflight', preflight); monkeypatch.setattr(L.S, 'command', submit)
    args = ['--campaign', str(old), '--output', str(output), '--submit']
    if response == '1435001;tigris':
        assert L.main(args) == 0 and L.P.read(output/'submission.json')['job_id'] == '1435001'
    else:
        with pytest.raises(ValueError, match='Unknown sbatch'): L.main(args)
        assert not (output/'submission.json').exists()
    with pytest.raises(FileExistsError): L.main(args)
    assert len(calls) == 2 and calls[0] == 'preflight'
    identity = L.P.read(output/'request.json')
    assert identity['declaration'] == L.DECLARATION and identity['declaration_sha256'] == L.P.digest(L.DECLARATION)
    assert not identity['authorizes_training'] and identity['backward_calls'] == identity['optimizer_updates'] == 0
    assert not identity['root_data_opened'] and identity['native_fp16_reduced_precision_reduction']
    assert not (old/'production.json').exists()
    for line in (output/'diagnostic.sha256').read_text().splitlines():
        digest, name = line.split('  '); assert L.P.sha(output/name) == digest
    script = (output/'worker.sh').read_bytes()
    assert b'--device cuda' in script and b'--threads 4' in script and b'--expected-manifest-sha256' in script
    assert b'\r\n' not in script and b'sha256sum --quiet -c diagnostic.sha256' in script
    assert before == {p.relative_to(old).as_posix(): L.P.sha(p) for p in old.rglob('*') if p.is_file()}


def test_preflight_failure_never_submits_or_writes_unknown_intent(tmp_path, monkeypatch):
    root, old, _ = campaign(tmp_path, monkeypatch, files=True); output = root/'diagnostics/new'
    monkeypatch.setattr(L.platform, 'system', lambda: 'Linux'); monkeypatch.setattr(L.platform, 'machine', lambda: 'aarch64')
    def fail(*a, **kw): raise RuntimeError('rejected initial request')
    monkeypatch.setattr(L.S, 'preflight', fail)
    monkeypatch.setattr(L.S, 'command', lambda *a, **kw: pytest.fail('No sbatch after failed preflight'))
    with pytest.raises(RuntimeError, match='rejected'): L.main(['--campaign', str(old), '--output', str(output), '--submit'])
    assert not (output/'submission_intent.json').exists() and not (output/'submission.json').exists()


@pytest.mark.parametrize('fault', ['source', 'launch_hash', 'gpu', 'platform', 'account'])
def test_invalid_original_authority_rejected_before_output_creation(tmp_path, monkeypatch, fault):
    root, old, launch = campaign(tmp_path, monkeypatch); output = root/'diagnostics/new'
    if fault == 'source': (old/'source/part_ev_particle_field/model.py').write_text('# changed\n')
    elif fault == 'launch_hash':
        launch['account'] = 'changed'; L.P.write(old/'launch.json', launch)
    else:
        launch.pop('content_hash')
        if fault == 'gpu': launch['resources']['gpu'] = 'a100'
        elif fault == 'platform': launch['platform'] = 'sporc'
        else: launch['account'] = 'invalid account'
        L.P.write(old/'launch.json', L.P.hashed(launch))
    with pytest.raises(ValueError): L.main(['--campaign', str(old), '--output', str(output)])
    assert not output.exists()


def test_wrong_submission_platform_and_output_boundary_create_no_files(tmp_path, monkeypatch):
    root, old, _ = campaign(tmp_path, monkeypatch)
    monkeypatch.setattr(L.platform, 'system', lambda: 'Windows')
    output = root/'diagnostics/new'
    with pytest.raises(ValueError, match='Linux'): L.main(['--campaign', str(old), '--output', str(output), '--submit'])
    assert not output.exists()
    with pytest.raises(ValueError, match='fresh owned'): L.main(['--campaign', str(old), '--output', str(old/'diagnostic')])
    assert not (old/'diagnostic').exists()


def test_worker_shell_syntax_and_login_launcher_without_site_packages(tmp_path, monkeypatch):
    root, old, launch = campaign(tmp_path, monkeypatch, files=True); output = root/'diagnostics/new'
    L.freeze(old, output, launch)
    bash = Path('C:/Program Files/Git/bin/bash.exe')
    executable = str(bash) if bash.is_file() else shutil.which('bash')
    if executable:
        process = subprocess.run([executable, '-n', str(output/'worker.sh')], text=True, capture_output=True)
        assert process.returncode == 0, process.stderr
    else:
        pytest.skip('Bash unavailable; worker syntax unverified')
    live = Path(L.__file__).resolve()
    process = subprocess.run([sys.executable, '-B', '-S', str(live), '--help'], text=True, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stdout+process.stderr
    assert '--submit' in process.stdout
