"""Paired flag logic, actual CPU fixtures and isolated launcher/source checks."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from scripts import diagnose_part_ev_particle_field_reduction_pair as D
from scripts import submit_part_ev_particle_field_reduction_pair as S

torch.set_num_threads(2)


@pytest.mark.parametrize('initial', [False, True])
def test_nested_scopes_restore_actual_setting_even_on_exception(initial):
    original = D.reduction_setting()
    try:
        with D.reduction_scope(initial):
            assert D.reduction_setting() is initial
            with pytest.raises(RuntimeError), D.reduction_scope(not initial):
                assert D.reduction_setting() is not initial
                raise RuntimeError('injected nested failure')
            assert D.reduction_setting() is initial
        assert D.reduction_setting() is original
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = original
    with pytest.raises(ValueError):
        with D.reduction_scope(1):
            pass


@pytest.mark.parametrize('native_setting', [False, True])
def test_identical_operand_pair_observes_both_flags_and_maps_outputs_correctly(native_setting):
    # Deliberately labelled logic fixture: CPU kernels do not simulate A100 flag effects.
    calls = []
    class LabelledAddmm:
        def __str__(self):
            return 'aten.addmm.default'
        def __call__(self, bias, left, right):
            flag = D.reduction_setting(); calls.append(flag)
            value = torch.addmm(bias, left, right)
            return torch.nextafter(value, torch.full_like(value, float('inf'))) if flag else value
    args = (torch.zeros(1, dtype=torch.float16), torch.ones(1, 2, dtype=torch.float16), torch.ones(2, 1, dtype=torch.float16))
    func = LabelledAddmm()
    with D.reduction_scope(native_setting):
        native = func(*args)
        before = [v.clone() for v in args]
        reference = D.F.rounded_operator_witness(args[1], args[2], args[0], native)
        row = D.paired_kernel(func, args, {}, native, reference, native_setting)
        assert D.reduction_setting() is native_setting
    assert calls == [native_setting, not native_setting, native_setting]
    assert row['enabled']['maximum_fp16_ulp_distance'] == 1
    assert row['disabled']['maximum_fp16_ulp_distance'] == 0
    assert row['native_same_flag_repeat']['exact'] and row['actual_operand_rounding_authenticated']
    assert all(torch.equal(a, b) for a, b in zip(args, before))
    assert row['worst_ulp_witness']['enabled_actual'] > row['worst_ulp_witness']['disabled_actual']


def test_native_operator_result_is_preserved_and_hooks_clean_up():
    model = torch.nn.Linear(3, 4).eval(); x = torch.arange(6).reshape(2, 3).float() / 10
    for enabled in (False, True):
        with D.reduction_scope(enabled), torch.autocast('cpu', dtype=torch.float16):
            expected = model(x)
            observer = D.PairedLinearObserver(enabled)
            with observer.attached(model):
                actual = model(x)
            assert torch.equal(actual, expected) and actual.dtype == torch.float16 and actual.requires_grad
            assert observer.rows['']['native_observed_flag'] is enabled
            assert observer.rows['']['alternate_observed_flag'] is not enabled
            assert D.reduction_setting() is enabled
        assert not observer.stack and not model._forward_hooks and not model._forward_pre_hooks
        assert all(p.grad is None for p in model.parameters())


def test_alternate_kernel_exception_restores_flag_and_observer_hooks(monkeypatch):
    model = torch.nn.Linear(3, 4).eval(); initial = D.F.D.parameter_digest(model); before = D.reduction_setting()
    original = D.paired_kernel
    def fail(*args, **kwargs):
        with D.reduction_scope(not before):
            raise RuntimeError('injected alternate kernel error')
    monkeypatch.setattr(D, 'paired_kernel', fail)
    observer = D.PairedLinearObserver(before)
    with pytest.raises(RuntimeError), observer.attached(model), torch.autocast('cpu', dtype=torch.float16):
        model(torch.ones(2, 3))
    assert D.reduction_setting() is before and not observer.stack
    assert not model._forward_hooks and not model._forward_pre_hooks and D.F.D.parameter_digest(model) == initial
    monkeypatch.setattr(D, 'paired_kernel', original)


def test_actual_full_model_pair_keeps_forward_failure_and_never_backpropagates(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Backward is forbidden')
    monkeypatch.setattr(torch.autograd, 'grad', forbidden); monkeypatch.setattr(torch.autograd, 'backward', forbidden)
    before = (D.reduction_setting(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    report = D.run(cases=((3, 618), (128, 1770)))
    assert report['diagnostic_complete'] and report['reduction_restored_to_entry']
    assert not report['full_predeclared_population_checked'] and not report['authorizes_training']
    assert report['backward_calls'] == report['optimizer_updates'] == 0 and not report['root_data_opened']
    assert report['execution'] == 'cpu_logic_and_fp16_emulation_not_A100_evidence'
    assert [c['arm_order'] for c in report['cases']] == [['enabled', 'disabled'], ['disabled', 'enabled']]
    for case in report['cases']:
        assert not case['errors'] and case['parameters_and_buffers_unchanged'] and case['parameter_gradients_unpopulated']
        for enabled in (True, False):
            arm = case['arms'][D.flag_name(enabled)]
            assert arm['reduction_enabled'] is enabled and len(arm['operator_pairs']) == 77
            for row in arm['operator_pairs'].values():
                assert row['native_observed_flag'] is enabled and row['alternate_observed_flag'] is not enabled
                assert row['enabled']['operand_sha256'] == row['disabled']['operand_sha256']
                assert row['enabled']['output_dtype'] == row['disabled']['output_dtype'] == 'torch.float16'
                assert abs(row['worst_ulp_witness']['fp64_minus_cpu_fsum']) < 1e-10
            assert arm['candidate_norm_to_fp32']['candidate_only_not_admission']
    assert report['cases'][0]['arms']['enabled']['native_to_fp32']['passed'] is False
    assert before == (D.reduction_setting(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    json.dumps(D.brief(report), allow_nan=False)


def test_failed_arm_preserves_diagnostic_error_and_global_state(monkeypatch):
    before = D.reduction_setting()
    def fail(*args, **kw):
        with D.reduction_scope(not before):
            raise RuntimeError('injected arm failure')
    monkeypatch.setattr(D, 'execute_arm', fail)
    report = D.run(cases=((1, 618),))
    assert not report['diagnostic_complete'] and 'injected arm failure' in report['cases'][0]['errors'][0]
    assert report['reduction_restored_to_entry'] and D.reduction_setting() is before


@pytest.mark.parametrize('kind', ['shape', 'nonfinite'])
def test_candidate_norm_never_broadcasts_or_hides_nonfinite_logits(kind):
    a = torch.ones(2, 10); b = a.clone()
    if kind == 'shape':
        b = b[:1]
    else:
        a[0, 0] = float('nan')
    with pytest.raises(ValueError):
        D.vector_norm_diagnostic(a, b)


def test_candidate_norm_is_per_jet_and_explicitly_non_admitting():
    b = torch.ones(2, 10); b[1] *= 1000; a = b.clone(); a[0, 0] += .02
    row = D.vector_norm_diagnostic(a, b)
    assert row['candidate_only_not_admission'] and row['per_jet'][0]['candidate_ratio'] > 1
    assert row['per_jet'][1]['candidate_ratio'] == 0 and row['maximum_candidate_ratio'] > 1


def test_cli_writes_exclusive_case_evidence_even_when_comparisons_fail(tmp_path, monkeypatch, capsys):
    fixture = dict(execution='labelled_cli_fixture', diagnostic_complete=True, reduction_on_entry=True,
        reduction_restored_to_entry=True, authorizes_training=False, cases=[dict(n=3, seed=618, errors=[], arms={})])
    def run(*args, **kwargs):
        kwargs['case_sink'](fixture['cases'][0]); return fixture
    monkeypatch.setattr(D, 'run', run)
    path = tmp_path / 'new/report.json'; before = torch.get_num_threads()
    assert D.main(['--output', str(path), '--threads', '1']) == 0 and torch.get_num_threads() == before
    assert json.loads(path.read_text()) == fixture
    assert json.loads((path.parent / 'cases/n3_s618.json').read_text()) == fixture['cases'][0]
    assert json.loads(capsys.readouterr().out)['authorizes_training'] is False
    with pytest.raises(FileExistsError):
        D.main(['--output', str(path)])


def campaign_fixture(tmp_path):
    campaign = tmp_path / 'existing_campaign'; source = campaign / 'source'
    (source / 'part_ev_particle_field_sporc').mkdir(parents=True)
    file = source / 'part_ev_particle_field_sporc/config.py'; file.write_text('# labelled submission fixture only\n')
    (campaign / 'source_manifest.json').write_text(json.dumps({'part_ev_particle_field_sporc/config.py': S.L.digest(file)}))
    (campaign / 'launch.json').write_text(json.dumps(dict(python=sys.executable, account='fixture_account')))
    return campaign


def test_preview_is_read_only_and_requests_one_job_for_both_arms(tmp_path, monkeypatch, capsys):
    campaign = campaign_fixture(tmp_path); output = tmp_path / 'new'
    def forbidden(*args, **kwargs):
        raise AssertionError('Preview contacted scheduler')
    monkeypatch.setattr(S.subprocess, 'run', forbidden)
    assert S.main(['--campaign', str(campaign), '--output', str(output)]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row['preview_only'] and row['reduction_arms'] == [True, False] and not row['authorizes_training']
    assert '--gres=gpu:a100:1' in row['request'] and '--time=00:30:00' in row['request'] and '--job-name=evpf_reduce_pair' in row['request']
    assert not output.exists() and not any(v.startswith('--dependency') for v in row['request'])


@pytest.mark.parametrize('response', ['22227000\n', 'unknown response\n'])
def test_fake_scheduler_freezes_all_support_and_submits_once(tmp_path, monkeypatch, response):
    campaign = campaign_fixture(tmp_path); output = tmp_path / 'new'; calls = []
    before = {p.relative_to(campaign).as_posix(): S.L.digest(p) for p in campaign.rglob('*') if p.is_file()}
    monkeypatch.setenv('SBATCH_DEPENDENCY', 'afterok:123'); monkeypatch.setenv('SBATCH_ARRAY_INX', '1-99')
    monkeypatch.setattr(S.shutil, 'which', lambda v: '/fixture/' + v)
    def run(argv, **kwargs):
        calls.append(argv)
        assert not any(k.startswith(('SBATCH_', 'SLURM_')) for k in kwargs['env'])
        return subprocess.CompletedProcess(argv, 0, 'preflight fixture\n' if '--test-only' in argv else response, '')
    monkeypatch.setattr(S.subprocess, 'run', run)
    args = ['--campaign', str(campaign), '--output', str(output), '--submit']
    if response.startswith('222'):
        assert S.main(args) == 0 and (output / 'job_id.txt').read_text().strip() == '22227000'
    else:
        with pytest.raises(ValueError, match='Ambiguous'):
            S.main(args)
    assert len(calls) == 2 and '--test-only' in calls[0] and (output / 'submission_intent.json').exists()
    for name in ('diagnose.py', 'diagnose_part_ev_particle_field_forward.py', 'diagnose_part_ev_particle_field_precision.py', 'worker.sh'):
        assert (output / name).is_file()
    for line in (output / 'diagnostic.sha256').read_text().splitlines():
        digest, name = line.split('  '); assert S.L.digest(output / name) == digest
    with pytest.raises(FileExistsError):
        S.main(args)
    assert len(calls) == 2
    assert before == {p.relative_to(campaign).as_posix(): S.L.digest(p) for p in campaign.rglob('*') if p.is_file()}


def test_preflight_failure_never_submits(tmp_path, monkeypatch):
    campaign = campaign_fixture(tmp_path); output = tmp_path / 'new'; calls = []
    monkeypatch.setattr(S.shutil, 'which', lambda v: '/fixture/' + v)
    def run(argv, **kwargs):
        calls.append(argv); return subprocess.CompletedProcess(argv, 1, 'fixture resource rejection', '')
    monkeypatch.setattr(S.subprocess, 'run', run)
    with pytest.raises(subprocess.CalledProcessError):
        S.main(['--campaign', str(campaign), '--output', str(output), '--submit'])
    assert len(calls) == 1 and '--test-only' in calls[0] and not (output / 'submission_intent.json').exists()


def test_complete_frozen_bundle_executes_all_sixteen_cases_in_fresh_process(tmp_path):
    source = tmp_path / 'campaign/source'; source.mkdir(parents=True)
    shutil.copytree(D.ROOT / 'part_ev_particle_field', source / 'part_ev_particle_field', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'part_ev_fullscale').mkdir()
    for name in ('__init__.py', 'protocol.py'):
        shutil.copyfile(D.ROOT / 'part_ev_fullscale' / name, source / 'part_ev_fullscale' / name)
    before = {p.relative_to(source).as_posix(): D.F.D.sha(p) for p in source.rglob('*') if p.is_file()}
    manifest = source.parent / 'source_manifest.json'; manifest.write_text(json.dumps(before))
    output = tmp_path / 'standalone'; output.mkdir()
    for name, original in (('diagnose.py', D.__file__), ('diagnose_part_ev_particle_field_forward.py', D.F.__file__),
                           ('diagnose_part_ev_particle_field_precision.py', D.F.D.__file__)):
        shutil.copyfile(original, output / name)
    completed = subprocess.run([sys.executable, '-B', str(output / 'diagnose.py'), '--device', 'cpu', '--threads', '2',
        '--source', str(source), '--expected-manifest-sha256', D.F.D.sha(manifest), '--output', str(output / 'report.json')],
        cwd=output, text=True, capture_output=True, timeout=240)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    row = json.loads((output / 'report.json').read_text())
    assert row['diagnostic_complete'] and row['full_predeclared_population_checked'] and row['reduction_restored_to_entry']
    assert [(c['n'], c['seed']) for c in row['cases']] == list(D.CASES)
    assert len(list((output / 'cases').glob('*.json'))) == 16 and not row['authorizes_training']
    assert row['source_manifest_sha256'] == D.F.D.sha(manifest)
    assert before == {p.relative_to(source).as_posix(): D.F.D.sha(p) for p in source.rglob('*') if p.is_file()}


def test_worker_bash_syntax_and_forward_only_call_inventory(tmp_path):
    bash = Path('C:/Program Files/Git/bin/bash.exe'); executable = str(bash) if bash.is_file() else shutil.which('bash')
    if not executable:
        pytest.skip('Bash unavailable for generated worker syntax')
    campaign = campaign_fixture(tmp_path); worker = tmp_path / 'worker.sh'
    worker.write_text(S.L.worker_text(tmp_path / 'new', campaign / 'source', Path(sys.executable)), encoding='utf-8', newline='\n')
    completed = subprocess.run([executable, '-n', str(worker)], text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    tree = ast.parse(Path(D.__file__).read_text())
    calls = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert not {'grad', 'backward', 'step'} & set(calls)
