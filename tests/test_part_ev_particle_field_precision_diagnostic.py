"""Actual synthetic math and isolated submission tests; no GPU/job/data access."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from scripts import diagnose_part_ev_particle_field_precision as D
from scripts import submit_part_ev_particle_field_precision_diagnostic as S
from part_ev_particle_field import verification as V

torch.set_num_threads(1)


def test_remote_forward_failure_remains_failed_with_original_bound():
    a = torch.tensor([0.63427734375])
    b = torch.tensor([0.6302269697189331])
    row = D.comparison(a, b, .002, .002)
    assert row['passed'] is False
    assert row['maximum_tolerance_ratio'] == pytest.approx(1.2422730412088625)
    assert row['outside_tolerance_count'] == 1
    with pytest.raises(ValueError, match='Independent reference bound'):
        V.comparison(a, b, .002, .002)
    good = D.comparison(b, b, .002, .002)
    assert all(good[k] == v for k, v in V.comparison(b, b, .002, .002).items())


@pytest.mark.parametrize('kind', ['empty', 'shape', 'missing', 'nan', 'inf'])
def test_comparison_collects_invalid_tensors_as_json_safe_failures(kind):
    a = torch.ones(2)
    b = a.clone()
    if kind == 'empty':
        a = b = torch.empty(0)
    if kind == 'shape':
        b = b[:, None]
    if kind == 'missing':
        a = None
    if kind in ('nan', 'inf'):
        a[0] = float(kind)
    row = D.comparison(a, b, .01, .001)
    assert row['passed'] is False
    json.dumps(row, allow_nan=False)


def test_observation_hooks_preserve_forward_dtype_values_gradients_and_cleanup():
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    x = torch.arange(6).reshape(2, 3).float()
    with torch.autocast('cpu', dtype=torch.float16):
        expected = model(x)
    gradients = torch.autograd.grad(expected.float().sum(), tuple(model.parameters()))
    with D.trace_modules(model) as traces, torch.autocast('cpu', dtype=torch.float16):
        actual = model(x)
    observed = torch.autograd.grad(actual.float().sum(), tuple(model.parameters()))
    assert actual.dtype == expected.dtype == torch.float16
    assert torch.equal(actual, expected) and traces['1'].dtype == torch.float16
    assert all(torch.equal(a, b) for a, b in zip(gradients, observed))
    with pytest.raises(RuntimeError), D.trace_modules(model):
        raise RuntimeError('injected failure')
    assert all(not m._forward_hooks for m in model.modules())


def test_precision_counterfactual_keeps_gradient_connection_and_restores_methods_on_error():
    model = torch.nn.Module()
    model.embed1 = torch.nn.Linear(3, 4)
    before = D.parameter_digest(model)
    with pytest.raises(RuntimeError), D.precision_scope(model, 'embed1_fp32') as selected:
        with torch.autocast('cpu', dtype=torch.float16):
            value = model.embed1(torch.ones(2, 3))
        assert value.dtype == torch.float32 and selected == ['embed1']
        assert all(g is not None for g in torch.autograd.grad(value.sum(), tuple(model.parameters())))
        raise RuntimeError('injected failure')
    assert 'forward' not in model.embed1.__dict__ and D.parameter_digest(model) == before
    with torch.autocast('cpu', dtype=torch.float16):
        assert model.embed1(torch.ones(2, 3)).dtype == torch.float16


@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64])
def test_cotangent_and_ce_match_existing_objectives_without_half_precision_cotangent(dtype):
    leaf = torch.linspace(-1, 1, 20).reshape(2, 10).requires_grad_()
    logits = leaf.to(dtype)
    working = logits if dtype == torch.float64 else logits.float()
    weights = torch.arange(1, 11).float()[None] / 10
    expected = torch.autograd.grad((working * weights.to(working.dtype)).sum(), (leaf,), retain_graph=True)
    loss = torch.nn.functional.cross_entropy(working, torch.tensor([0, 9]))
    ce = torch.autograd.grad(loss, (leaf,), retain_graph=True)
    result = D.derivatives(logits, (leaf,), (1., 16.))
    assert torch.equal(result['trials'][0]['cotangent'][0], expected[0])
    assert torch.equal(result['trials'][0]['cross_entropy'][0], ce[0])
    assert result['trials'][0]['cotangent'][0].dtype == leaf.dtype
    assert result['loss'] == loss.detach()


def test_frozen_source_requires_unchanged_complete_manifest(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    file = source / 'fixture.py'
    file.write_bytes(b'# original\n')
    with pytest.raises(ValueError, match='manifest'):
        D.frozen_manifest(source)
    manifest = tmp_path / 'source_manifest.json'
    manifest.write_text(json.dumps({'fixture.py': D.sha(file)}))
    assert D.frozen_manifest(source) == D.sha(manifest)
    file.write_bytes(b'# edited\n')
    with pytest.raises(ValueError, match='differs'):
        D.frozen_manifest(source)


def test_outputs_cannot_overwrite_or_enter_frozen_campaigns(tmp_path):
    existing = tmp_path / 'existing.json'
    existing.write_text('preserve')
    with pytest.raises(FileExistsError):
        D.safe_output(existing, tmp_path)
    for relative in ('checkpoints/run/new.json', 'source/new.json', 'part_ev_particle_field/new.json'):
        with pytest.raises(ValueError):
            D.safe_output(tmp_path / relative, tmp_path)
    assert existing.read_text() == 'preserve'
    assert D.safe_output(tmp_path / '.tmp/local.json', tmp_path) == tmp_path / '.tmp/local.json'


def test_actual_full_cpu_diagnostic_collects_both_cases_all_gradients_and_counterfactuals():
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark)
    row = D.run(device='cpu', profiles=('current_amp', 'stem_fp32'))
    assert row['diagnostic_complete'] and not row['authorizes_training']
    assert row['optimizer_updates'] == 0 and not row['root_data_opened']
    assert row['execution'] == 'cpu_fp16_emulation_not_GPU_evidence'
    assert row['comparison_measure'] == 'original_elementwise_diagnostic_not_v2_admission'
    assert row['admission_gradient_policy']['version'] == 'particle_field_amp_gradient_l2_v2'
    assert row['gpu_name'] is None and len(row['diagnostic_sha256']) == 64
    assert [(c['n'], c['seed']) for c in row['cases']] == list(D.CASES)
    for case in row['cases']:
        assert case['parameters'] == 2458763 and case['gradient_tensors'] == 227
        assert case['parameters_and_buffers_unchanged'] and not case['errors']
        assert case['fp32_to_independent_fp64']['all_passed']
        assert not case['profiles']['current_amp']['counterfactual_precision_exception']
        assert case['profiles']['stem_fp32']['fp32_linear_modules'] == ['embed1', 'embed2']
        for profile in case['profiles'].values():
            assert len(profile['layers_to_fp32']) > 90
            assert profile['sensitive_dtypes_and_shapes']['sensitive']['forward']['coefficients'] == ['torch.float32']
            for against in ('amp_to_fp32', 'amp_to_independent_fp64'):
                for objective in ('cotangent', 'cross_entropy'):
                    item = profile['trials'][0][against]['gradients'][objective]
                    assert len(item['tensors']) == 227
                    assert item['failed_tensors'] == [n for n, r in item['tensors'].items() if not r['passed']]
    # The observed forward problem is retained even when collection succeeds.
    assert not row['cases'][0]['profiles']['current_amp']['trials'][0]['amp_to_fp32']['value']['passed']
    assert not row['baseline_comparisons_passed']
    json.dumps(D.brief(row), allow_nan=False)
    assert previous == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                        torch.backends.cudnn.benchmark)


def campaign_fixture(tmp_path):
    campaign = tmp_path / 'existing_campaign'
    source = campaign / 'source'
    (source / 'part_ev_particle_field_sporc').mkdir(parents=True)
    file = source / 'part_ev_particle_field_sporc/config.py'
    file.write_text('# labelled submission fixture, never GPU evidence\n')
    (campaign / 'source_manifest.json').write_text(json.dumps({'part_ev_particle_field_sporc/config.py': D.sha(file)}))
    (campaign / 'launch.json').write_text(json.dumps(dict(python=sys.executable, account='test_account')))
    return campaign


def test_launcher_preview_does_not_create_files_or_call_scheduler(tmp_path, monkeypatch, capsys):
    campaign = campaign_fixture(tmp_path)
    output = tmp_path / 'diagnostic'
    def forbidden(*a, **kw):
        raise AssertionError('Preview contacted scheduler')
    monkeypatch.setattr(S.subprocess, 'run', forbidden)
    assert S.main(['--campaign', str(campaign), '--output', str(output)]) == 0
    assert not output.exists()
    row = json.loads(capsys.readouterr().out)
    assert row['preview_only'] and row['authorizes_training'] is False
    assert '--gres=gpu:a100:1' in row['request'] and '--time=00:30:00' in row['request']
    assert not any('--dependency' in v for v in row['request'])


@pytest.mark.parametrize('response', ['22225000\n', 'unrecognized scheduler reply\n'])
def test_fake_scheduler_submits_one_isolated_job_and_never_retries(tmp_path, monkeypatch, response):
    campaign = campaign_fixture(tmp_path)
    before = {p.relative_to(campaign).as_posix(): D.sha(p) for p in campaign.rglob('*') if p.is_file()}
    output = tmp_path / 'new_diagnostic'
    calls = []
    monkeypatch.setenv('SBATCH_DEPENDENCY', 'afterok:123')
    monkeypatch.setenv('SBATCH_ARRAY_INX', '1-10')
    monkeypatch.setenv('SBATCH_QOS', 'unrelated')
    monkeypatch.setattr(S.shutil, 'which', lambda x: '/labelled/fake/' + x)
    def run(argv, **kwargs):
        calls.append(argv)
        assert not any(k.startswith(('SBATCH_', 'SLURM_')) for k in kwargs['env'])
        return subprocess.CompletedProcess(argv, 0, 'preflight OK\n' if '--test-only' in argv else response, '')
    monkeypatch.setattr(S.subprocess, 'run', run)
    args = ['--campaign', str(campaign), '--output', str(output), '--submit']
    if response.startswith('222'):
        assert S.main(args) == 0
        assert (output / 'job_id.txt').read_text().strip() == '22225000'
    else:
        with pytest.raises(ValueError, match='Ambiguous'):
            S.main(args)
        assert not (output / 'job_id.txt').exists()
    assert len(calls) == 2 and '--test-only' in calls[0] and '--test-only' not in calls[1]
    assert (output / 'submission_intent.json').is_file()
    with pytest.raises(FileExistsError):
        S.main(args)
    assert len(calls) == 2
    worker = (output / 'worker.sh').read_text()
    assert '--device cuda' in worker and '--output' in worker and '\r' not in worker
    assert 'torch.distributed.run' not in worker and 'run_part_ev_particle_field_sporc.py' not in worker
    for line in (output / 'diagnostic.sha256').read_text().splitlines():
        hashed, name = line.split('  ')
        assert D.sha(output / name) == hashed
    after = {p.relative_to(campaign).as_posix(): D.sha(p) for p in campaign.rglob('*') if p.is_file()}
    assert before == after


def test_preflight_failure_never_submits_job(tmp_path, monkeypatch):
    campaign = campaign_fixture(tmp_path)
    output = tmp_path / 'new_diagnostic'
    calls = []
    monkeypatch.setattr(S.shutil, 'which', lambda x: '/labelled/fake/' + x)
    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1, 'fixture: partition unavailable', '')
    monkeypatch.setattr(S.subprocess, 'run', run)
    with pytest.raises(subprocess.CalledProcessError):
        S.main(['--campaign', str(campaign), '--output', str(output), '--submit'])
    assert len(calls) == 1 and '--test-only' in calls[0]
    assert not (output / 'submission_intent.json').exists()


def test_submission_refuses_modified_source_or_output_inside_campaign(tmp_path):
    campaign = campaign_fixture(tmp_path)
    with pytest.raises(ValueError, match='outside campaigns'):
        S.output_path(campaign / 'new_diagnostic', campaign)
    (campaign / 'source/part_ev_particle_field_sporc/config.py').write_text('# changed')
    with pytest.raises(ValueError, match='manifest'):
        S.authenticate(campaign)


def test_manifest_replacement_after_submission_is_rejected_before_model_execution(monkeypatch):
    monkeypatch.setattr(D, 'source_modules', lambda *a, **kw: ((None,) * 5, {}, 'a' * 64))
    with pytest.raises(ValueError, match='submission identity'):
        D.run(expected_manifest_sha256='b' * 64)


def test_successful_collection_with_failed_comparisons_has_exit_zero_and_never_authorizes(tmp_path, monkeypatch, capsys):
    fixture = dict(execution='labelled_logic_fixture_not_GPU_evidence', diagnostic_complete=True,
                   baseline_comparisons_passed=False, diagnostic_only=True, authorizes_training=False,
                   cases=[dict(n=3, seed=618, profiles={}, errors={})])
    monkeypatch.setattr(D, 'run', lambda *a, **kw: fixture)
    before = torch.get_num_threads()
    path = tmp_path / 'new_report.json'
    assert D.main(['--output', str(path), '--threads', '1']) == 0
    assert torch.get_num_threads() == before and json.loads(path.read_text()) == fixture
    assert json.loads(capsys.readouterr().out)['baseline_comparisons_passed'] is False
    with pytest.raises(FileExistsError):
        D.main(['--output', str(path)])


def test_standalone_frozen_tool_uses_authenticated_snapshot_in_fresh_process(tmp_path):
    source = tmp_path / 'campaign/source'
    source.mkdir(parents=True)
    shutil.copytree(D.ROOT / 'part_ev_particle_field', source / 'part_ev_particle_field',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'part_ev_fullscale').mkdir()
    for name in ('__init__.py', 'protocol.py'):
        shutil.copyfile(D.ROOT / 'part_ev_fullscale' / name, source / 'part_ev_fullscale' / name)
    before = {p.relative_to(source).as_posix(): D.sha(p) for p in source.rglob('*') if p.is_file()}
    manifest = source.parent / 'source_manifest.json'
    manifest.write_text(json.dumps(before))
    standalone = tmp_path / 'standalone_diagnostic'
    standalone.mkdir()
    tool = standalone / 'diagnose.py'
    shutil.copyfile(D.__file__, tool)
    output = standalone / 'report.json'
    completed = subprocess.run(
        [sys.executable, '-B', str(tool), '--source', str(source), '--device', 'cpu', '--threads', '1',
         '--profiles', 'current_amp', '--expected-manifest-sha256', D.sha(manifest), '--output', str(output)],
        cwd=standalone, text=True, capture_output=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    row = json.loads(output.read_text())
    assert row['diagnostic_complete'] and not row['baseline_comparisons_passed']
    assert row['source_manifest_sha256'] == D.sha(manifest) and row['diagnostic_sha256'] == D.sha(tool)
    assert row['authorizes_training'] is False
    after = {p.relative_to(source).as_posix(): D.sha(p) for p in source.rglob('*') if p.is_file()}
    assert before == after


def test_generated_worker_has_valid_bash_syntax(tmp_path):
    bash = Path('C:/Program Files/Git/bin/bash.exe')
    executable = str(bash) if bash.is_file() else shutil.which('bash')
    if not executable:
        pytest.skip('Bash is unavailable; generated worker syntax check remains pending')
    campaign = campaign_fixture(tmp_path)
    worker = tmp_path / 'worker.sh'
    worker.write_text(S.worker_text(tmp_path / 'diagnostic', campaign / 'source', Path(sys.executable)),
                      encoding='utf-8', newline='\n')
    completed = subprocess.run([executable, '-n', str(worker)], text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
