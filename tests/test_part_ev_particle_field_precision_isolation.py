"""Actual local forwards and scope integrity; never synthetic GH200 admission."""
import ast
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
from scripts import diagnose_part_ev_particle_field_precision_isolation as D
from part_ev_particle_field import model as M, fixtures
from part_ev_particle_field.forward_policy import logit_witness

torch.set_num_threads(2)


def forbidden(*a, **kw):
    raise AssertionError('Forward diagnostic must not call backward/autograd.grad')


@pytest.fixture(scope='module')
def report():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, 'backward', forbidden)
        patch.setattr(torch.autograd, 'grad', forbidden)
        return D.run(cases=((2, 618), (3, 618), (128, 1770)))


def test_real_model_all_four_precision_profiles_raw_outputs_and_reconstruction(report):
    assert report['diagnostic_complete'] and report['native_repeats_exact']
    assert not report['authorizes_training'] and not report['full_predeclared_population_checked']
    assert report['execution'] == 'cpu_fp16_emulation_not_GPU_evidence'
    assert report['optimizer_updates'] == report['backward_calls'] == 0 and not report['root_data_opened']
    assert report['profile_selection'] == 'none'
    for case in report['cases']:
        assert not case['errors'] and case['parameters_and_buffers_unchanged']
        assert case['original_inputs_unchanged'] and case['parameter_gradients_unpopulated']
        assert list(case['profiles']) == list(D.P.PROFILES)
        assert len(case['fp32_precision']['linear_gemms']) == 77
        if case['n'] in D.P.ORACLE_LENGTHS:
            assert case['fp32_to_independent_fp64']['passed'] and case['fp32_ce_to_independent_fp64']['passed']
        for name, profile in case['profiles'].items():
            selected = set(D.P.PROFILES[name]); precision = profile['precision']
            assert len(precision['linear_gemms']) == 77 and len(precision['exact_gelus']) == 14
            for module, gemm in precision['linear_gemms'].items():
                expected = 'torch.float32' if module in selected else 'torch.float16'
                assert gemm['input_dtype'] == gemm['weight_dtype'] == gemm['output_dtype'] == expected
                assert gemm['actual_operands_authenticated']
            for module, gelu in precision['exact_gelus'].items():
                assert gelu['output_dtype'] == ('torch.float32' if module in selected else 'torch.float16')
                assert gelu['approximate'] == 'none'
            dtype = torch.float32 if 'classifier2' in selected else torch.float16
            assert profile['output_dtype'] == str(dtype)
            actual = torch.tensor(profile['raw_logits'], dtype=dtype)
            reference = torch.tensor(case['fp32_logits'], dtype=torch.float32)
            for jet, witness in enumerate(profile['to_fp32']['per_jet']):
                e = (actual[jet].double()-reference[jet].double()).norm().item()
                limit = .002+.002*reference[jet].double().norm().item()
                assert witness['error_l2'] == pytest.approx(e, abs=1e-14)
                assert witness['maximum_tolerance_ratio'] == pytest.approx(e/limit, abs=1e-12)
            if name == 'current_amp':
                original = logit_witness(actual.numpy(), reference.numpy())
                assert profile['to_fp32']['maximum_tolerance_ratio'] == original['maximum_tolerance_ratio']
                assert profile['to_fp32']['criterion_met'] == original['passed']
    json.dumps(report, allow_nan=False)


def test_fp32_counterfactual_outputs_are_not_rounded_to_half_for_comparison():
    actual = torch.full((2, 10), 1.0004, dtype=torch.float32)
    reference = torch.ones((2, 10))
    raw = D.per_jet(actual, reference); rounded = D.per_jet(actual.half(), reference)
    assert raw['actual_dtype'] == 'torch.float32' and raw['per_jet'][0]['error_l2'] > 0
    assert rounded['per_jet'][0]['error_l2'] == 0 and not raw['authorizes_training']


@pytest.mark.parametrize('fault', ['shape', 'actual_dtype', 'reference_dtype', 'nonfinite'])
def test_invalid_vector_comparisons_fail_closed(fault):
    a = torch.ones(2, 10, dtype=torch.float16); b = torch.ones(2, 10)
    if fault == 'shape': a = a[:1]
    elif fault == 'actual_dtype': a = a.double()
    elif fault == 'reference_dtype': b = b.half()
    elif fault == 'nonfinite': a[0, 0] = float('nan')
    with pytest.raises(ValueError): D.per_jet(a, b)


def test_scope_restores_existing_methods_and_every_override_after_exception():
    model = M.build_model(trim=False, checkpointed=False)
    saved = lambda value: value
    model.embed1.forward = saved
    original = {n: m.__dict__.get('forward') for n, m in model.named_modules()}
    before = D.D.parameter_digest(model)
    with pytest.raises(RuntimeError, match='injected'):
        with D.precision_scope(model, 'stem_classifier_fp32'):
            assert model.embed1.forward is not saved
            with D.precision_scope(model, 'stem_fp32'): pass
            raise RuntimeError('injected')
    assert all(m.__dict__.get('forward') is original[n] for n, m in model.named_modules())
    assert D.D.parameter_digest(model) == before and model.embed1.forward is saved


def test_missing_precision_override_is_detected_by_actual_gemms_and_other_profiles_survive(monkeypatch):
    original = D.precision_scope
    @contextmanager
    def broken(model, profile):
        if profile == 'classifier_fp32': yield
        else:
            with original(model, profile): yield
    monkeypatch.setattr(D, 'precision_scope', broken)
    report = D.run(cases=((2, 618),))
    case = report['cases'][0]
    assert not report['diagnostic_complete'] and not report['authorizes_training']
    assert 'Observed GEMM precision' in case['errors']['classifier_fp32']
    assert set(case['profiles']) == set(D.P.PROFILES)-{'classifier_fp32'}
    assert case['parameters_and_buffers_unchanged'] and case['native_after_restoration_repeat_exact']


def test_numerical_failure_is_preserved_without_becoming_collection_failure(monkeypatch):
    original = D.execute
    def perturbed(*a, **kw):
        result = original(*a, **kw)
        if kw.get('amp', True) and kw.get('audit', True) and a[2] == 'classifier_fp32':
            # Labelled corruption fixture, not native or GPU numerical evidence.
            result['logits'] += .25
            result['ce_loss'] = torch.nn.functional.cross_entropy(result['logits'].float(), torch.tensor([0, 9]))
        return result
    monkeypatch.setattr(D, 'execute', perturbed)
    report = D.run(cases=((2, 618),))
    assert report['diagnostic_complete'] and not report['authorizes_training']
    summary = D.brief(report)
    assert summary['profiles']['classifier_fp32']['fp32_forward_failures']
    assert summary['profiles']['classifier_fp32']['fp64_forward_failed_jets'] == 2
    assert summary['profile_selection'] == 'none'


def test_collection_failure_retains_cases_and_restores_backend_flags(monkeypatch):
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None))
    def fail(*a, **kw): raise RuntimeError('injected reference failure')
    monkeypatch.setattr(D, 'execute', fail)
    report = D.run(cases=((1, 618), (2, 618)))
    assert not report['diagnostic_complete'] and len(report['cases']) == 2
    assert all('injected reference failure' in c['errors']['references_or_repeat'] for c in report['cases'])
    assert previous == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None))


@pytest.mark.parametrize('fault', ['not_cuda', 'wrong_gpu', 'wrong_capability', 'two_visible', 'wrong_backend'])
def test_rejection_only_hardware_fixtures_cannot_reach_model_or_source(monkeypatch, fault):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: fault != 'not_cuda')
    monkeypatch.setattr(torch.cuda, 'set_device', lambda *a: None)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda *a: 'A100' if fault == 'wrong_gpu' else 'NVIDIA GH200')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda *a: (8, 0) if fault == 'wrong_capability' else (9, 0))
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2 if fault == 'two_visible' else 1)
    monkeypatch.setattr(D.D, 'source_modules', lambda *a, **kw: pytest.fail('Invalid hardware must not import source'))
    prior = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = fault != 'wrong_backend'
        with pytest.raises(ValueError, match='GH200|remain True'): D.run(device='cuda')
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prior


def test_exclusive_summary_case_publication_and_no_hidden_training_calls(tmp_path, monkeypatch, report, capsys):
    report = deepcopy(report)
    def run(*a, **kw):
        for case in report['cases']: kw['case_sink'](case)
        return report
    monkeypatch.setattr(D, 'run', run)
    output = tmp_path/'new/report.json'; threads = torch.get_num_threads()
    assert D.main(['--output', str(output), '--threads', '1']) == 0
    assert torch.get_num_threads() == threads
    assert len(list((output.parent/'cases').glob('*.json'))) == 3
    summary = json.loads((output.parent/'summary.json').read_text())
    assert summary['report_sha256'] == D.D.sha(output) and not summary['authorizes_training']
    assert summary == json.loads(capsys.readouterr().out)
    with pytest.raises(FileExistsError): D.main(['--output', str(output)])
    with pytest.raises(FileExistsError): D.write_new_json(output, {})
    calls = [n.func.attr for n in ast.walk(ast.parse(Path(D.__file__).read_text()))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert not {'backward', 'grad', 'step', 'DataLoader', 'load'} & set(calls)


def test_complete_frozen_standalone_population_without_live_checkout(tmp_path):
    source = tmp_path/'campaign/source'; source.mkdir(parents=True)
    shutil.copytree(D.ROOT/'part_ev_particle_field', source/'part_ev_particle_field',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source/'part_ev_fullscale').mkdir()
    for name in ('__init__.py', 'protocol.py'):
        shutil.copyfile(D.ROOT/'part_ev_fullscale'/name, source/'part_ev_fullscale'/name)
    before = {p.relative_to(source).as_posix(): D.D.sha(p) for p in source.rglob('*') if p.is_file()}
    manifest = source.parent/'source_manifest.json'; manifest.write_text(json.dumps(before))
    output = tmp_path/'standalone'; output.mkdir()
    for path in (Path(D.__file__), Path(D.D.__file__), Path(D.P.__file__)): shutil.copyfile(path, output/path.name)
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    process = subprocess.run([sys.executable, '-B', '-s', str(output/Path(D.__file__).name),
        '--device', 'cpu', '--threads', '2', '--source', str(source),
        '--expected-manifest-sha256', D.D.sha(manifest), '--output', str(output/'report.json')],
        cwd=output, env=env, text=True, capture_output=True, timeout=240)
    assert process.returncode == 0, process.stdout+process.stderr
    report = json.loads((output/'report.json').read_text()); summary = json.loads((output/'summary.json').read_text())
    assert report['diagnostic_complete'] and report['full_predeclared_population_checked'] and report['native_repeats_exact']
    assert [(c['n'], c['seed']) for c in report['cases']] == list(D.P.CASES)
    assert len(list((output/'cases').glob('*.json'))) == 16
    assert sum('independent_fp64_logits' in c for c in report['cases']) == 8
    assert report['source_manifest_sha256'] == D.D.sha(manifest)
    assert report['support_sha256'] == D.D.sha(output/Path(D.D.__file__).name)
    assert report['policy_sha256'] == D.D.sha(output/Path(D.P.__file__).name)
    assert summary['report_sha256'] == D.D.sha(output/'report.json')
    assert all(v['cases'] == 16 and v['jets'] == 32 and v['fp64_reference_jets'] == 16 for v in summary['profiles'].values())
    assert not summary['authorizes_training'] and summary['execution'] == 'cpu_fp16_emulation_not_GPU_evidence'
    assert before == {p.relative_to(source).as_posix(): D.D.sha(p) for p in source.rglob('*') if p.is_file()}
