"""Numerical reference and evidence binding checks; no GPU or scheduler calls."""
from copy import deepcopy
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from scripts import investigate_part_ev_reciprocal_core_derivatives as I

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def toy():
    """Independent smooth seven-leaf potential, with exact analytic force."""
    def weighted(x):
        return (x * torch.linspace(.1, 1.1, x.numel(), dtype=x.dtype).reshape_as(x)).sum()

    def analytic(x, anchor, bias, valid, P, T, t, q):
        curvature = P.square().sum() + T.square().sum() + q.exp()
        return anchor * x.cos() + curvature * x + bias.mean()

    def scalar(x, anchor, bias, valid, P, T, t, q):
        energy = (anchor * x.sin()).sum() + .5 * (
            P.square().sum() + T.square().sum() + q.exp()) * x.square().sum() + bias.mean() * x.sum()
        return torch.autograd.grad(energy, x, create_graph=True)[0]

    def program(force):
        def run(x, anchor, bias, valid, P, T, t, q):
            for _ in range(2):
                x = x - .5 * t.sigmoid() * force(x, anchor, bias, valid, P, T, t, q)
            return x
        return run

    source = tuple(t.requires_grad_() for t in (
        torch.tensor([[.2, -.1, .3], [.5, -.7, .4]]), torch.full((2, 3), .15),
        torch.tensor([.3, -.4]), torch.tensor([.1, -.2]), torch.tensor([.2, .3]),
        torch.tensor(.1), torch.tensor(-.2)))
    core = SimpleNamespace(C=SimpleNamespace(weighted=weighted), scalar_force=scalar,
        force=analytic, finite_program=program(scalar), two_steps=program(analytic))
    return core, source, torch.ones(2, 3, dtype=torch.bool)


def test_original_fp32_weights_are_upcast_instead_of_regenerating_a_fp64_objective():
    core, source, valid = toy()
    w = I.original_weights(core, source)
    assert w.dtype == torch.float32
    assert torch.equal(w, torch.linspace(.1, 1.1, w.numel()).reshape_as(w))
    assert not torch.equal(w.double(), torch.linspace(.1, 1.1, w.numel(), dtype=torch.float64).reshape_as(w))
    row = I.evaluate(core, source, valid, w, torch.float64)
    assert torch.equal(row['objective'], (row['output'] * w.double()).sum())
    wrong = core.C.weighted(row['output'])
    assert float(row['objective']) != float(wrong)


@pytest.mark.parametrize('change', ['half', 'double'])
def test_initial_operands_must_be_original_fp32_before_upcasting(change):
    core, source, _ = toy()
    source = tuple(v.half() if change == 'half' else v.double() for v in source)
    with pytest.raises(ValueError, match='original CPU FP32'):
        I.original_weights(core, source)


def test_both_full_two_step_implementations_match_an_independent_smooth_potential():
    core, source, valid = toy()
    w = I.original_weights(core, source)
    scalar = I.evaluate(core, source, valid, w, torch.float64)
    analytic = I.evaluate(core, source, valid, w, torch.float64, scalar=False)
    assert len(scalar['gradients']) == 7
    for a, b in zip(I.fields(scalar).values(), I.fields(analytic).values()):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    assert all(float(v.norm()) > 0 for v in scalar['gradients'])
    fd = I.finite_differences(core, source, valid, w, scalar)
    assert [v['leaf'] for v in fd] == list(I.NAMES)
    for leaf in fd:
        assert [v['power'] for v in leaf['sweep']] == list(I.FD_POWERS)
        fixed = next(v for v in leaf['sweep'] if v['power'] == -12)
        assert fixed['finite'] and fixed['absolute_error'] < 1e-7
    assert [v['seed'] for v in fd][-2:] == [None, None]


def test_directions_are_fixed_normalized_private_and_leave_inputs_rng_and_autocast_unchanged(monkeypatch):
    core, source, valid = toy()
    before = [v.detach().clone() for v in source]
    rng = torch.get_rng_state().clone()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: (_ for _ in ()).throw(AssertionError('CUDA query')))
    w = I.original_weights(core, source)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        row = I.evaluate(core, source, valid, w, torch.float64)
        assert torch.is_autocast_enabled('cpu')
        I.finite_differences(core, source, valid, w, row)
    assert not torch.is_autocast_enabled('cpu')
    for i, v in enumerate(source):
        d = I.direction(v, i)
        assert torch.equal(d, I.direction(v, i))
        torch.testing.assert_close(d.norm(), torch.tensor(1., dtype=torch.float64))
        assert torch.equal(before[i], v.detach()) and v.grad is None
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_reference_results_remain_explicit_and_strict_json_serializable(value):
    a = torch.tensor(value)
    stats = I.describe(a)
    error = I.difference(a, torch.tensor(0.))
    assert stats['finite'] is False and stats['nonfinite_elements'] == 1 and stats['scalar'] is None
    assert error['finite'] is False and error['l2_error'] is None and error['observed_scalar'] is None
    json.dumps(dict(stats=stats, error=error), allow_nan=False)
    assert 'passed' not in error


def test_errors_are_descriptive_and_zero_references_do_not_invent_relative_accuracy():
    row = I.difference(torch.tensor([3., 4.]), torch.zeros(2))
    assert row['l2_error'] == 5. and row['max_abs_error'] == 4.
    assert row['relative_l2_error'] is None and 'passed' not in row
    with pytest.raises(ValueError, match='shapes'):
        I.difference(torch.zeros(2), torch.zeros(3))
    with pytest.raises(ValueError, match='seven'):
        I.fields(dict(force=torch.zeros(1), output=torch.zeros(1), gradients=[]))


@pytest.mark.parametrize('case', I.CASES)
def test_real_frozen_core_fp64_full_derivatives_match_analytic_and_fixed_finite_differences(case):
    from part_ev_reciprocal_refinement_v2 import core_probe as core
    before = deepcopy(core.QUALIFICATION)
    rng = torch.get_rng_state().clone()
    roles, details = I.case_references(core, case)
    assert core.QUALIFICATION == before and core.LOSS_SCALE == 2. ** -20
    assert torch.equal(rng, torch.get_rng_state())
    for value in details['analytic_fp64_vs_scalar_fp64'].values():
        assert value['finite'] and value['relative_l2_error'] < 1e-9
    for leaf in details['finite_differences']:
        # These fixed steps test derivative correctness; the report still keeps
        # every step, including the truncation/cancellation regimes.
        power = -34 if leaf['leaf'] == 'state' else -12
        value = next(v for v in leaf['sweep'] if v['power'] == power)
        assert value['finite'] and value['relative_error'] < 1e-6
    assert all(t.dtype == torch.float64 for t in I.fields(roles['scalar_fp64']).values())
    assert all(t.dtype == torch.float32 for t in I.fields(roles['scalar_fp32']).values())
    assert details['objective']['reference_loss_scale'] == 1.
    assert len(details['operands']) == 7 and details['objective']['coefficients']['dtype'] == 'torch.float32'


@pytest.fixture
def archive(tmp_path, monkeypatch):
    """Reduced two-case mocked computation/reviewer, real packet hashes/validators."""
    from part_ev_reciprocal_core_precision import protocol as P, compute as C, policy as K
    from part_ev_reciprocal_refinement_v2 import core_probe as core
    d = tmp_path / 'saved'
    d.mkdir()
    monkeypatch.setattr(K, 'CASES', I.CASES)
    raw = dict(banks=[], traces=[])
    by_case = {}
    for case in I.CASES:
        n = case[0]
        shapes = ((2, n, 128), (2, n, 128), (2, 8, n, n), (8, 16, 128), (512, 128), (), ())
        by_case[case] = dict(force=torch.zeros(2, n, 128), output=torch.zeros(2, n, 128),
                            scaled_gradients=[torch.zeros(s) for s in shapes])
    for red, power in K.arms():
        for case in I.CASES:
            role = by_case[case]
            packet = dict(case=list(case), power=power, reduction=red,
                roles={name: role for name in ('analytic_amp', 'scalar_amp', 'cpu_scalar_amp')},
                first_force_fp32=role['force'])
            raw['banks'].append(dict(case=list(case), power=power, reduction=red,
                raw=P.save(d, f'banks/r{red}_p{power}_n{case[0]}.pt', packet), checks=C.case_checks(core, packet)))
    for red in K.REDUCTIONS:
        for case in K.TRACE_CASES:
            raw['traces'].append(dict(case=list(case), reduction=red,
                                     checks=dict(first_identical_inputs_different_output=None)))
    req = dict(source_sha256='b' * 64, content_hash='a' * 64)
    report = dict(schema=I.A.DIAGNOSTIC_SCHEMA, job='22263279', complete=True, raw=raw)
    P.write(d / 'results/report.json', P.sealed(report))
    api = SimpleNamespace(load=lambda path: (req, None, None, None), checked=P.checked,
                          sha=P.sha, tensor_load=P.tensor_load, verify_ref=P.verify_ref)
    reviewed = dict(schema=I.A.DIAGNOSTIC_SCHEMA, complete=True, source_sha256=req['source_sha256'],
        allocation=dict(job='22263279', state='COMPLETED', exit_code='0:0'),
        authorizes_training=False, changes_admission=False, adopts_alternative=False, summary=C.summary(raw))

    def references(core, case):
        role = C.unpack(by_case[case], case[0], 1.)
        return {name: role for name in I.REFERENCES}, dict(case=list(case))

    real_references = I.case_references
    monkeypatch.setattr(I, 'case_references', references)
    monkeypatch.setattr(C, 'role', lambda core, case, *args, **kwargs: (by_case[case], []))
    return SimpleNamespace(d=d, P=api, C=C, core=core, reviewed=reviewed, report=report,
                           sha=P.sha(d / 'results/report.json'), real_references=real_references)


def analyze(f):
    return I.analyze_archive(f.d, f.P, f.C, f.core, f.reviewed, reviewed_report_sha256=f.sha)


def test_archive_requires_all_six_arms_and_compares_all_three_saved_roles_and_all_seven_gradients(archive):
    f = archive
    before = {p: I.A.sha(p) for p in f.d.rglob('*') if p.is_file()}
    row = analyze(f)
    assert row['analysis_complete'] and len(row['cases']) == 2
    assert all(row[k] is False for k in ('authorizes_training', 'changes_admission', 'adopts_alternative',
                                       'full_80_case_admission', 'reference_is_mixed_precision_program'))
    for case in row['cases']:
        assert len(case['saved_arms']) == 6
        for arm in case['saved_arms']:
            assert arm['cpu_amp_reproduction']['bitwise_equal']
            assert set(arm['saved_vs_references']) == {'analytic_amp', 'scalar_amp', 'cpu_scalar_amp'}
            for role in arm['saved_vs_references'].values():
                assert set(role) == set(I.REFERENCES)
                assert all(set(v) == set(I.NAMES) | {'force', 'output'} for v in role.values())
    assert before == {p: I.A.sha(p) for p in f.d.rglob('*') if p.is_file()}
    target = f.d.parent / 'analysis.json'
    I.A.write_report(target, row)
    assert target.stat().st_size < 2 * 2 ** 20
    assert I.A.checked(target)['diagnostic_report_sha256'] == f.sha


def test_real_reference_stdout_and_full_sidecar_remain_bounded_and_do_not_hide_nonfinites(archive, monkeypatch):
    f = archive
    monkeypatch.setattr(I, 'case_references', f.real_references)
    row = analyze(f)
    compact = I.summary(row)
    assert len(compact['cases']) == 2 and compact['authorizes_training'] is False
    for case in compact['cases']:
        assert case['fp64_analytic_scalar_finite'] is True
        assert len(case['t_raw_finite_differences']) == len(I.FD_POWERS)
        assert len(case['saved_t_raw']) == 6
    p = f.d.parent / 'full.json'
    I.A.write_report(p, row)
    assert p.stat().st_size < 2 * 2 ** 20
    row['cases'][0]['analytic_fp64_vs_scalar_fp64']['t_raw'].update(finite=False, relative_l2_error=None)
    compact = I.summary(row)
    assert compact['cases'][0]['fp64_analytic_scalar_finite'] is False
    assert compact['cases'][0]['fp64_analytic_scalar_max_relative_l2'] is None
    json.dumps(compact, allow_nan=False)


@pytest.mark.parametrize('field', ['complete', 'source_sha256', 'authorizes_training', 'changes_admission',
                                  'adopts_alternative', 'job', 'state', 'exit_code'])
def test_archive_rejects_missing_or_changed_independent_authority(archive, field):
    f = archive
    if field in ('job', 'state', 'exit_code'):
        f.reviewed['allocation'][field] = 'wrong'
    elif field == 'source_sha256':
        f.reviewed[field] = 'wrong'
    else:
        f.reviewed[field] = not f.reviewed[field]
    with pytest.raises(ValueError, match='independently rebuilt'):
        analyze(f)


@pytest.mark.parametrize('prefix', ['/regenerated_cpu_reference/t_raw', '/old_gpu_reproduction/0/anchor'])
def test_failed_historical_reproduction_does_not_support_new_reference_binding(archive, prefix):
    archive.reviewed['summary']['arms'][0]['failures'] = [dict(case=[7, 4291, 0.], failed=[prefix])]
    with pytest.raises(ValueError, match='reproduction failed'):
        analyze(archive)


def test_changed_packet_or_bound_report_cannot_be_investigated(archive):
    f = archive
    with pytest.raises(ValueError, match='independently reviewed bytes'):
        I.analyze_archive(f.d, f.P, f.C, f.core, f.reviewed, reviewed_report_sha256='wrong')
    ref = f.report['raw']['banks'][0]['raw']
    p = f.d / 'results' / ref['file']
    p.write_bytes(p.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='Changed packet'):
        analyze(f)


def test_mid_investigation_report_change_blocks_output(archive):
    f = archive
    original = f.P.load
    calls = []

    def load(path):
        calls.append(path)
        if len(calls) == 2:
            p = f.d / 'results/report.json'
            p.write_text(p.read_text() + '\n')
        return original(path)

    f.P.load = load
    with pytest.raises(ValueError, match='changed during investigation'):
        analyze(f)


def test_incomplete_bank_inventory_is_rejected_before_references(archive):
    f = archive
    f.report['raw']['banks'].pop()
    from part_ev_reciprocal_core_precision import protocol as P
    # Deliberately alter only this disposable fixture; the production writer
    # correctly forbids overwriting an existing frozen artifact.
    (f.d / 'results/report.json').write_text(json.dumps(P.sealed(f.report)))
    f.sha = P.sha(f.d / 'results/report.json')
    with pytest.raises(ValueError, match='inventory'):
        analyze(f)


def test_current_cpu_amp_reproduction_cannot_be_skipped(archive, monkeypatch):
    f = archive
    monkeypatch.setattr(f.C, 'compare_roles', lambda *args: {'t_raw': {'passed': False}})
    with pytest.raises(ValueError, match='historical CPU AMP reproduction failed'):
        analyze(f)


def test_python310_grammar_and_cli_scope():
    path = ROOT / 'scripts/investigate_part_ev_reciprocal_core_derivatives.py'
    ast.parse(path.read_text(), feature_version=(3, 10))
    r = subprocess.run([sys.executable, '-B', str(path), '--help'], text=True, capture_output=True)
    assert r.returncode == 0 and '--expected-job' in r.stdout and '--report' in r.stdout
    assert '--submit' not in r.stdout and '--dtype' not in r.stdout and '--step' not in r.stdout


def test_cold_cli_cannot_skip_the_recorded_frozen_review(tmp_path):
    # A minimal authenticated source closure deliberately fails inside review.
    # No scheduler or real frozen campaign is represented by this fixture.
    A = I.A
    d = tmp_path / 'saved'
    root = d / 'source/part_ev_reciprocal_core_precision'
    root.mkdir(parents=True)
    for name in ('__init__.py', 'compute.py'):
        (root / name).write_text('')
    (root / 'protocol.py').write_text('from pathlib import Path\nimport hashlib\ndef sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()\n')
    (root / 'cli.py').write_text("def review(directory):raise RuntimeError('FROZEN_REVIEW_MUST_RUN')\n")
    manifest = {p.relative_to(d / 'source').as_posix(): A.sha(p) for p in (d / 'source').rglob('*') if p.is_file()}
    req = dict(schema=A.DIAGNOSTIC_SCHEMA, output=str(d), original=str(tmp_path / 'original'),
               source_sha256=A.digest(manifest), python=sys.executable)
    (d / 'source_manifest.json').write_text(json.dumps(manifest))
    (d / 'request.json').write_text(json.dumps(dict(req, content_hash=A.digest(req))))
    (d / 'results').mkdir()
    (d / 'results/report.json').write_text('{}')
    before = {p: A.sha(p) for p in d.rglob('*') if p.is_file()}
    target = tmp_path / 'analysis.json'
    r = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/investigate_part_ev_reciprocal_core_derivatives.py'),
        '--diagnostic', str(d), '--expected-job', '22263279', '--report', str(target)], cwd=tmp_path,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), text=True, capture_output=True)
    assert r.returncode != 0 and 'FROZEN_REVIEW_MUST_RUN' in r.stderr
    assert not target.exists() and before == {p: A.sha(p) for p in d.rglob('*') if p.is_file()}
