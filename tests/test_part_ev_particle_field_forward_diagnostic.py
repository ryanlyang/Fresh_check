"""Bounded mathematical/source/submission checks for the isolated forward tool."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts import diagnose_part_ev_particle_field_forward as D
from scripts import submit_part_ev_particle_field_forward_diagnostic as S
from part_ev_particle_field import config as C

torch.set_num_threads(2)


def test_ulp_distance_handles_sign_zero_subnormals_and_adjacent_values():
    eps = 2. ** -24
    a = torch.tensor([-eps, -0., eps, 2 * eps], dtype=torch.float16)
    b = torch.tensor([0., 0., 0., eps], dtype=torch.float16)
    assert np.array_equal(D.half_ulp_distance(a, b), [1, 0, 1, 1])
    assert D.half_ulp_distance(torch.tensor([-0.], dtype=torch.float16), torch.tensor([0.], dtype=torch.float16))[0] == 0
    with pytest.raises(ValueError):
        D.half_ulp_distance(a.float(), b)
    with pytest.raises(ValueError):
        D.half_ulp_distance(torch.tensor([float('inf')], dtype=torch.float16), b[:1])


def test_actual_rounded_operands_and_bias_have_independent_cpu_dot_witness():
    left = torch.ones((1, 3), dtype=torch.float16)
    right = torch.tensor([[1000.], [.3], [-1000.]], dtype=torch.float16)
    bias = torch.tensor([.1], dtype=torch.float16)
    actual = torch.addmm(bias, left, right)
    row = D.rounded_operator_witness(left, right, bias, actual)
    witness = row['worst_absolute_difference_witness']
    assert witness['cpu_fsum'] == float(right[1, 0]) + float(bias[0])
    assert witness['fp64_minus_cpu_fsum'] == 0
    assert row['maximum_fp16_ulp_distance'] == 0 and row['output_dtype'] == 'torch.float16'
    assert all(len(value) == 64 for value in row['operand_sha256'].values())
    changed = torch.nextafter(actual, torch.full_like(actual, float('inf')))
    observed = D.rounded_operator_witness(left, right, bias, changed)
    assert observed['maximum_fp16_ulp_distance'] == 1 and observed['unequal_elements'] == 1
    assert observed['elements_more_than_one_ulp'] == 0


@pytest.mark.parametrize('kind', ['dtype', 'layout', 'nonfinite'])
def test_invalid_operator_evidence_is_not_silently_cast_or_broadcast(kind):
    left = torch.ones((1, 2), dtype=torch.float16)
    right = torch.ones((2, 3), dtype=torch.float16)
    out = left @ right
    if kind == 'dtype':
        left = left.float()
    if kind == 'layout':
        out = out[:, :1]
    if kind == 'nonfinite':
        right[0, 0] = float('nan')
    with pytest.raises(ValueError):
        D.rounded_operator_witness(left, right, None, out)


@pytest.mark.parametrize('bias', [False, True])
def test_operator_observer_captures_actual_fp16_without_replacing_native_result(bias):
    model = torch.nn.Linear(3, 4, bias=bias).eval()
    x = torch.linspace(-.7, .6, 6).reshape(2, 3)
    with torch.autocast('cpu', dtype=torch.float16):
        expected = model(x)
    observer = D.LinearObserver()
    with observer.attached(model), torch.autocast('cpu', dtype=torch.float16):
        actual = model(x)
    assert torch.equal(actual, expected) and actual.dtype == torch.float16 and actual.requires_grad
    assert observer.rows['']['actual_operand_rounding_authenticated']
    assert not observer.stack and all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    assert all(p.grad is None for p in model.parameters())


def test_observation_exception_cleans_hooks_and_preserves_state(monkeypatch):
    model = torch.nn.Linear(3, 4).eval(); original = D.D.parameter_digest(model)
    def fail(*a, **kw):
        raise RuntimeError('injected reference failure')
    monkeypatch.setattr(D, 'rounded_operator_witness', fail)
    observer = D.LinearObserver()
    with pytest.raises(RuntimeError), observer.attached(model), torch.autocast('cpu', dtype=torch.float16):
        model(torch.ones(2, 3))
    assert not observer.stack and not model._forward_hooks and not model._forward_pre_hooks
    assert D.D.parameter_digest(model) == original


def test_replay_rounds_all_operands_and_restores_forward_after_exception():
    model = torch.nn.Linear(2, 1).eval()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1., -1.]])); model.bias.fill_(.0003)
    initial = D.D.parameter_digest(model)
    x = torch.tensor([[1.0001, 1.0002]])
    with pytest.raises(RuntimeError), D.rounded_linear_replay(model), torch.autocast('cpu', dtype=torch.float16):
        actual = model(x)
        # Both inputs round to 1: their contribution cancels exactly.
        assert torch.equal(actual, torch.tensor([[.0003]], dtype=torch.float16))
        raise RuntimeError('injected replay failure')
    assert 'forward' not in model.__dict__ and D.D.parameter_digest(model) == initial
    assert all(p.grad is None for p in model.parameters())


def test_full_original_and_capacity_cases_have_no_backward_or_optimizer(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError('Backward is forbidden in the forward-only diagnostic')
    monkeypatch.setattr(torch.autograd, 'grad', forbidden)
    monkeypatch.setattr(torch.autograd, 'backward', forbidden)
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    report = D.run(cases=((3, 618), (128, 1770)))
    assert report['diagnostic_complete'] and not report['full_predeclared_population_checked']
    assert report['optimizer_updates'] == report['backward_calls'] == 0 and report['root_data_opened'] is False
    assert report['execution'] == 'cpu_fp16_emulation_not_GPU_evidence' and not report['authorizes_training']
    for case in report['cases']:
        assert not case['errors'] and case['parameters_and_buffers_unchanged'] and case['parameter_gradients_unpopulated']
        assert len(case['operators']) == case['linear_modules'] == 77
        assert len(case['block_propagation']) == 12
        assert all(row['same_fp32_input_repeat_exact'] and row['fp32_repeat_to_full_reference']['passed'] for row in case['block_propagation'])
        assert all(row['actual_operand_rounding_authenticated'] and row['output_dtype'] == 'torch.float16' for row in case['operators'].values())
        for row in case['operators'].values():
            assert row['maximum_fp16_ulp_distance'] >= 0
            assert abs(row['worst_absolute_difference_witness']['fp64_minus_cpu_fsum']) < 1e-10
    assert report['cases'][0]['native_amp_to_fp32']['passed'] is False
    assert report['cases'][0]['fp32_to_independent_fp64']['passed']
    assert old == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    json.dumps(report, allow_nan=False)


def test_legacy_source_without_gradient_v2_metadata_is_supported(monkeypatch):
    monkeypatch.delattr(C, 'AMP_GRADIENT_POLICY')
    report = D.run(cases=((1, 618),))
    assert report['diagnostic_complete'] and report['admission_gradient_policy'] is None


def test_case_failure_is_retained_and_flags_state_are_restored(monkeypatch):
    def fail(*a, **kw):
        raise RuntimeError('injected forward failure')
    monkeypatch.setattr(D, 'execute', fail)
    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    report = D.run(cases=((1, 618), (1, 1770)))
    assert not report['diagnostic_complete'] and len(report['cases']) == 2
    assert all('injected forward failure' in c['errors'][0] for c in report['cases'])
    assert before == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)


def test_cli_keeps_original_failed_comparisons_and_exclusive_per_case_evidence(tmp_path, monkeypatch, capsys):
    report = dict(execution='labelled_logic_fixture', diagnostic_complete=True, authorizes_training=False,
        cases=[dict(n=3, seed=618, errors=[], native_amp_to_fp32=dict(passed=False, maximum_tolerance_ratio=1.24))])
    def run(*a, **kw):
        kw['case_sink'](report['cases'][0]); return report
    monkeypatch.setattr(D, 'run', run)
    output = tmp_path / 'new/report.json'; before = torch.get_num_threads()
    assert D.main(['--output', str(output), '--threads', '1']) == 0
    assert torch.get_num_threads() == before
    assert json.loads(output.read_text()) == report
    assert json.loads((output.parent / 'cases/n3_s618.json').read_text()) == report['cases'][0]
    assert json.loads(capsys.readouterr().out)['authorizes_training'] is False
    with pytest.raises(FileExistsError):
        D.main(['--output', str(output)])
    with pytest.raises(FileExistsError):
        D.write_new_json(output, {})


def campaign_fixture(tmp_path):
    campaign = tmp_path / 'existing_campaign'; source = campaign / 'source'
    (source / 'part_ev_particle_field_sporc').mkdir(parents=True)
    file = source / 'part_ev_particle_field_sporc/config.py'
    file.write_text('# labelled source/submission fixture only\n')
    (campaign / 'source_manifest.json').write_text(json.dumps({'part_ev_particle_field_sporc/config.py': S.L.digest(file)}))
    (campaign / 'launch.json').write_text(json.dumps(dict(python=sys.executable, account='fixture_account')))
    return campaign


def test_preview_creates_nothing_and_contacts_no_scheduler(tmp_path, monkeypatch, capsys):
    campaign = campaign_fixture(tmp_path); output = tmp_path / 'new_diagnostic'
    def forbidden(*a, **kw):
        raise AssertionError('Preview contacted scheduler')
    monkeypatch.setattr(S.subprocess, 'run', forbidden)
    assert S.main(['--campaign', str(campaign), '--output', str(output)]) == 0
    assert not output.exists()
    row = json.loads(capsys.readouterr().out)
    assert row['preview_only'] and not row['authorizes_training']
    assert '--gres=gpu:a100:1' in row['request'] and '--time=00:30:00' in row['request']
    assert '--job-name=evpf_forward_diag' in row['request']
    assert not any(v.startswith('--dependency') for v in row['request'])


@pytest.mark.parametrize('response', ['22226000\n', 'ambiguous response\n'])
def test_fake_submission_freezes_complete_worker_and_never_retries(tmp_path, monkeypatch, response):
    campaign = campaign_fixture(tmp_path); output = tmp_path / 'new_diagnostic'; calls = []
    before = {p.relative_to(campaign).as_posix(): S.L.digest(p) for p in campaign.rglob('*') if p.is_file()}
    monkeypatch.setenv('SBATCH_DEPENDENCY', 'afterok:123'); monkeypatch.setenv('SBATCH_ARRAY_INX', '1-20')
    monkeypatch.setattr(S.shutil, 'which', lambda x: '/fixture/' + x)
    def run(argv, **kw):
        calls.append(argv)
        assert not any(k.startswith(('SBATCH_', 'SLURM_')) for k in kw['env'])
        return subprocess.CompletedProcess(argv, 0, 'preflight fixture\n' if '--test-only' in argv else response, '')
    monkeypatch.setattr(S.subprocess, 'run', run)
    args = ['--campaign', str(campaign), '--output', str(output), '--submit']
    if response.startswith('222'):
        assert S.main(args) == 0 and (output / 'job_id.txt').read_text().strip() == '22226000'
    else:
        with pytest.raises(ValueError, match='Ambiguous'):
            S.main(args)
    assert len(calls) == 2 and '--test-only' in calls[0]
    assert (output / 'submission_intent.json').exists()
    for name in ('diagnose.py', 'diagnose_part_ev_particle_field_precision.py', 'worker.sh'):
        assert (output / name).is_file()
    for line in (output / 'diagnostic.sha256').read_text().splitlines():
        digest, name = line.split('  '); assert S.L.digest(output / name) == digest
    with pytest.raises(FileExistsError):
        S.main(args)
    assert len(calls) == 2
    assert before == {p.relative_to(campaign).as_posix(): S.L.digest(p) for p in campaign.rglob('*') if p.is_file()}


def test_preflight_failure_submits_no_job(tmp_path, monkeypatch):
    campaign = campaign_fixture(tmp_path); output = tmp_path / 'new_diagnostic'; calls = []
    monkeypatch.setattr(S.shutil, 'which', lambda x: '/fixture/' + x)
    def run(argv, **kw):
        calls.append(argv); return subprocess.CompletedProcess(argv, 1, 'fixture rejection', '')
    monkeypatch.setattr(S.subprocess, 'run', run)
    with pytest.raises(subprocess.CalledProcessError):
        S.main(['--campaign', str(campaign), '--output', str(output), '--submit'])
    assert len(calls) == 1 and '--test-only' in calls[0] and not (output / 'submission_intent.json').exists()


def test_frozen_tool_support_and_source_execute_without_live_checkout(tmp_path):
    source = tmp_path / 'campaign/source'; source.mkdir(parents=True)
    shutil.copytree(D.ROOT / 'part_ev_particle_field', source / 'part_ev_particle_field',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'part_ev_fullscale').mkdir()
    for name in ('__init__.py', 'protocol.py'):
        shutil.copyfile(D.ROOT / 'part_ev_fullscale' / name, source / 'part_ev_fullscale' / name)
    before = {p.relative_to(source).as_posix(): D.D.sha(p) for p in source.rglob('*') if p.is_file()}
    manifest = source.parent / 'source_manifest.json'; manifest.write_text(json.dumps(before))
    output = tmp_path / 'standalone'; output.mkdir()
    shutil.copyfile(D.__file__, output / 'diagnose.py')
    shutil.copyfile(D.D.__file__, output / 'diagnose_part_ev_particle_field_precision.py')
    completed = subprocess.run([sys.executable, '-B', str(output / 'diagnose.py'), '--device', 'cpu', '--threads', '2',
        '--source', str(source), '--expected-manifest-sha256', D.D.sha(manifest), '--output', str(output / 'report.json')],
        cwd=output, text=True, capture_output=True, timeout=180)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((output / 'report.json').read_text())
    assert report['diagnostic_complete'] and report['full_predeclared_population_checked']
    assert [(c['n'], c['seed']) for c in report['cases']] == list(D.CASES)
    assert len(list((output / 'cases').glob('*.json'))) == 16
    assert report['source_manifest_sha256'] == D.D.sha(manifest) and report['support_sha256'] == D.D.sha(output / 'diagnose_part_ev_particle_field_precision.py')
    assert report['authorizes_training'] is False and report['backward_calls'] == 0
    assert before == {p.relative_to(source).as_posix(): D.D.sha(p) for p in source.rglob('*') if p.is_file()}


def test_generated_worker_syntax_and_no_training_interfaces(tmp_path):
    bash = Path('C:/Program Files/Git/bin/bash.exe')
    executable = str(bash) if bash.is_file() else shutil.which('bash')
    if not executable:
        pytest.skip('Bash unavailable for generated worker syntax')
    campaign = campaign_fixture(tmp_path); worker = tmp_path / 'worker.sh'
    worker.write_text(S.L.worker_text(tmp_path / 'new', campaign / 'source', Path(sys.executable)), encoding='utf-8', newline='\n')
    result = subprocess.run([executable, '-n', str(worker)], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    tree = ast.parse(Path(D.__file__).read_text())
    calls = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert 'backward' not in calls and 'grad' not in calls and 'step' not in calls
