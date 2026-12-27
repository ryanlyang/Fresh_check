#!/usr/bin/env python3
"""CPU-only two-step derivative references for two authenticated saved core cases.

Run from the recorded diagnostic interpreter. This investigation does not change
the mixed-precision candidate, its objective, its admission gates or any old file.
"""
import argparse
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
_helper = Path(__file__).with_name('analyze_part_ev_reciprocal_core_traces.py')
_spec = importlib.util.spec_from_file_location('_reciprocal_saved_archive', _helper)
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

SCHEMA = 'reciprocal_two_step_cpu_derivative_investigation_v1'
CASES = ((7, 4291, 0.), (65, 4291, 0.))
NAMES = ('state', 'anchor', 'bias', 'P', 'T', 't_raw', 'q_raw')
REFERENCES = ('scalar_fp32', 'scalar_fp64', 'analytic_fp64')
POWERS = (-20, -19, -18)
# The zero initial state has a large derivative. Keep the entire broad sweep;
# neither a best step nor a passing interval is selected after seeing results.
FD_POWERS = (-8, -10, -12, -14, -16, -18, -22, -26, -30, -34, -38)
DIRECTION_SEED = 20261226
LIMITATIONS = (
    'Two synthetic cases only; this is not the complete 80-case admission bank. '
    'FP32/FP64 references disable autocast and change internal rounding relative to AMP. '
    'FP64 is a numerical reference, not exact arithmetic or the derivative of a quantized hardware program. '
    'Initial operands are deterministically regenerated from frozen source/seed, not byte-checked against '
    'unrecorded historical initial tensors. Saved CPU AMP reproduction is reported separately. '
    'Objective weights are the frozen CPU FP32 weights, upcast without regenerating FP64 linspace. '
    'Historical CUDA objective coefficient bytes were not saved and are not asserted identical. '
    'Each nonscalar leaf has one fixed normalized direction, which cannot verify every component. '
    'Finite differences rerun the scalar-potential program; all step sizes and errors are retained. '
    'No new tolerance, precision policy, scale, reduction setting or training authorization is adopted.')


def number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def describe(tensor):
    finite = bool(tensor.isfinite().all())
    wide = tensor.detach().double()
    return dict(A.tensor_id(tensor), finite=finite,
                nonfinite_elements=int((~tensor.isfinite()).sum()),
                l2=number(wide.norm()) if finite else None,
                maximum_absolute=number(wide.abs().max()) if finite else None,
                scalar=number(wide) if tensor.numel() == 1 else None)


def difference(observed, reference):
    """Descriptive errors only: no qualification threshold or `passed` field."""
    if observed.shape != reference.shape:
        raise ValueError('Reference and observed shapes differ')
    finite = bool(observed.isfinite().all() and reference.isfinite().all())
    delta = observed.detach().double() - reference.detach().double()
    norm = float(reference.detach().double().norm()) if finite else None
    error = float(delta.norm()) if finite else None
    return dict(finite=finite, l2_error=number(error) if finite else None,
                reference_l2=number(norm) if finite else None,
                relative_l2_error=number(error / norm) if finite and norm else None,
                max_abs_error=number(delta.abs().max()) if finite else None,
                observed_scalar=number(observed) if observed.numel() == 1 else None,
                reference_scalar=number(reference) if reference.numel() == 1 else None)


def original_weights(core, source):
    """Differentiate the frozen FP32 linear objective to recover its coefficients."""
    import torch
    if any(t.device.type != 'cpu' or t.dtype != torch.float32 for t in source):
        raise ValueError('Regenerate the original CPU FP32 leaves before upcasting')
    probe = torch.zeros_like(source[0], requires_grad=True)
    with torch.enable_grad(), torch.autocast('cpu', enabled=False):
        weights = torch.autograd.grad(core.C.weighted(probe), probe)[0]
    if weights.dtype != torch.float32 or not bool(weights.isfinite().all()):
        raise ValueError('Finite original FP32 objective coefficients required')
    return weights.detach().clone()


def leaves(source, dtype):
    return tuple(t.detach().to(dtype).clone().requires_grad_() for t in source)


def evaluate(core, source, valid, weights, dtype, *, scalar=True):
    """Retain the full differentiable two-step graph, including force derivatives."""
    import torch
    xs = leaves(source, dtype)
    with torch.enable_grad(), torch.autocast('cpu', enabled=False):
        args = (*xs[:3], valid, *xs[3:])
        force = (core.scalar_force if scalar else core.force)(*args)
        output = (core.finite_program if scalar else core.two_steps)(*args)
        objective = (output * weights.to(dtype)).sum()
        gradients = torch.autograd.grad(objective, xs)
    return dict(force=force.detach(), output=output.detach(),
                gradients=[v.detach() for v in gradients], objective=objective.detach())


def fields(role):
    if len(role['gradients']) != len(NAMES):
        raise ValueError('All seven outer leaf gradients required')
    return dict(force=role['force'], output=role['output'], **dict(zip(NAMES, role['gradients'])))


def compare_roles(observed, reference):
    a, b = fields(observed), fields(reference)
    return {name: difference(a[name], b[name]) for name in a}


def direction(tensor, index):
    import torch
    if tensor.ndim == 0:
        return torch.ones_like(tensor, dtype=torch.float64)
    generator = torch.Generator(device='cpu').manual_seed(DIRECTION_SEED + index)
    signs = (2 * torch.randint(0, 2, tensor.shape, generator=generator, dtype=torch.int64) - 1).double()
    return signs / signs.norm()


def scalar_value(core, source, valid, weights):
    import torch
    xs = leaves(source, torch.float64)
    with torch.enable_grad(), torch.autocast('cpu', enabled=False):
        output = core.finite_program(*xs[:3], valid, *xs[3:])
        value = (output * weights.double()).sum()
    return float(value.detach())


def finite_differences(core, source, valid, weights, reference):
    import torch
    base = tuple(t.detach().double() for t in source)
    rows = []
    for index, name in enumerate(NAMES):
        d = direction(base[index], index)
        derivative = float((reference['gradients'][index] * d).sum())
        values = []
        for power in FD_POWERS:
            h = 2. ** power
            plus, minus = list(base), list(base)
            plus[index] = base[index] + h * d
            minus[index] = base[index] - h * d
            positive = scalar_value(core, plus, valid, weights)
            negative = scalar_value(core, minus, valid, weights)
            estimate = (positive - negative) / (2 * h)
            error = abs(estimate - derivative)
            values.append(dict(power=power, step=h,
                objective_plus=number(positive), objective_minus=number(negative),
                central_difference=number(estimate), absolute_error=number(error),
                relative_error=number(error / abs(derivative)) if derivative else None,
                finite=all(math.isfinite(x) for x in (positive, negative, estimate, derivative)),
                actual_plus_l2=float((plus[index] - base[index]).norm()),
                actual_minus_l2=float((minus[index] - base[index]).norm())))
        rows.append(dict(leaf=name, direction=describe(d),
            seed=None if base[index].ndim == 0 else DIRECTION_SEED + index,
            fp64_scalar_directional_derivative=number(derivative), sweep=values))
    return rows


def case_references(core, case):
    import torch
    if tuple(core.NAMES) != NAMES:
        raise ValueError('Original seven-leaf order required')
    source, valid = core.FB.operands(case, torch.device('cpu'))
    if len(source) != 7 or source[0].shape != (2, case[0], 128) or valid.dtype != torch.bool:
        raise ValueError('Original unmodified core dimensions/mask required')
    before = [A.tensor_id(v) for v in (*source, valid)]
    weights = original_weights(core, source)
    roles = dict(scalar_fp32=evaluate(core, source, valid, weights, torch.float32),
                 scalar_fp64=evaluate(core, source, valid, weights, torch.float64),
                 analytic_fp64=evaluate(core, source, valid, weights, torch.float64, scalar=False))
    fd = finite_differences(core, source, valid, weights, roles['scalar_fp64'])
    if before != [A.tensor_id(v) for v in (*source, valid)]:
        raise ValueError('Reference evaluation changed original inputs')
    details = dict(case=list(case), operands=dict(zip(NAMES, before[:-1])), mask=before[-1],
        objective=dict(definition='sum(two_step_output * frozen_CPU_FP32_weights_upcast_to_reference_dtype)',
                       coefficients=describe(weights), reference_loss_scale=1.),
        references={name: dict(objective=describe(row['objective']),
                    tensors={k: describe(t) for k, t in fields(row).items()}) for name, row in roles.items()},
        scalar_fp32_vs_scalar_fp64=compare_roles(roles['scalar_fp32'], roles['scalar_fp64']),
        analytic_fp64_vs_scalar_fp64=compare_roles(roles['analytic_fp64'], roles['scalar_fp64']),
        finite_differences=fd)
    return roles, details


def analyze_archive(directory, P, C, core, reviewed, *, reviewed_report_sha256):
    import torch
    directory = A.plain(directory)
    req, _, _, _ = P.load(directory)
    path = directory / 'results/report.json'
    before = P.sha(path)
    report = P.checked(path)
    if before != reviewed_report_sha256:
        raise ValueError('Investigation report differs from independently reviewed bytes')
    identity = reviewed.get('allocation', {})
    if (reviewed.get('schema') != A.DIAGNOSTIC_SCHEMA or reviewed.get('complete') is not True
        or reviewed.get('source_sha256') != req['source_sha256'] or identity.get('job') != report['job']
        or identity.get('state') != 'COMPLETED' or identity.get('exit_code') != '0:0'
        or any(reviewed.get(k) is not False for k in ('authorizes_training', 'changes_admission', 'adopts_alternative'))):
        raise ValueError('Complete independently rebuilt frozen diagnostic review required')
    C.summary(report['raw'])  # All six 80-case arms and all four traces remain mandatory.
    for arm in reviewed['summary']['arms']:
        for failure in arm['failures']:
            if any('/regenerated_cpu_reference' in v or '/old_gpu_reproduction' in v for v in failure['failed']):
                raise ValueError('Historical CPU/A100 reproduction failed; references cannot be bound')
    results = []
    used = []
    for case in CASES:
        print('Investigating full two-step CPU derivatives: ' + str(case), file=sys.stderr, flush=True)
        roles, details = case_references(core, case)
        rows = [v for v in report['raw']['banks'] if tuple(v['case']) == case]
        if [(v['reduction'], v['power']) for v in rows] != [(r, p) for r in (True, False) for p in POWERS]:
            raise ValueError('All six ordered arms required for each investigation case')
        saved = []
        cache = {}
        for row in rows:
            packet = P.tensor_load(directory / 'results', row['raw'])
            used.append(row['raw'])
            if (packet['case'] != row['case'] or packet['power'] != row['power']
                or packet['reduction'] is not row['reduction']):
                raise ValueError('Investigation packet identity changed')
            C.case_checks(core, packet)
            scale = 2. ** row['power']
            if row['power'] not in cache:
                cache[row['power']] = C.role(core, case, torch.device('cpu'), scale, scalar=True)[0]
            cpu = cache[row['power']]
            checks = C.compare_roles(core, packet['roles']['cpu_scalar_amp'], cpu, case[0], scale)
            if C.failures(checks):
                raise ValueError('Selected historical CPU AMP reproduction failed')
            repro = dict(bitwise_equal=C.parity(packet['roles']['cpu_scalar_amp'], cpu),
                         original_frozen_checks=checks)
            comparisons = {}
            for name, value in packet['roles'].items():
                unpacked = C.unpack(value, case[0], scale)
                comparisons[name] = {key: compare_roles(unpacked, roles[key]) for key in REFERENCES}
            saved.append(dict(reduction=row['reduction'], power=row['power'], packet=row['raw'],
                              cpu_amp_reproduction=repro, saved_vs_references=comparisons))
        details['saved_arms'] = saved
        results.append(details)
    P.load(directory)
    if P.sha(path) != before:
        raise ValueError('Diagnostic report changed during investigation')
    for ref in used:
        P.verify_ref(directory / 'results', ref)
    return dict(schema=SCHEMA, analysis_complete=True, authorizes_training=False,
        changes_admission=False, adopts_alternative=False, full_80_case_admission=False,
        reference_is_mixed_precision_program=False, diagnostic=str(directory),
        diagnostic_source_sha256=req['source_sha256'], request_sha256=req['content_hash'],
        diagnostic_report_sha256=before, allocation=identity,
        independent_frozen_review_summary=reviewed['summary'],
        investigation_source_sha256=A.sha(Path(__file__)), archive_helper_source_sha256=A.sha(_helper),
        fixed_settings=dict(cases=[list(c) for c in CASES], finite_difference_powers=list(FD_POWERS),
                            direction_seed=DIRECTION_SEED, threads=2, autocast=False),
        cases=results, limitations=LIMITATIONS)


def summary(row):
    cases = []
    for case in row['cases']:
        agreement = case['analytic_fp64_vs_scalar_fp64']
        relative = [v['relative_l2_error'] for v in agreement.values() if v['relative_l2_error'] is not None]
        finite = all(v['finite'] for v in agreement.values())
        t_fd = next(v for v in case['finite_differences'] if v['leaf'] == 't_raw')
        cases.append(dict(case=case['case'],
            reference_t_raw={name: value['tensors']['t_raw']['scalar'] for name, value in case['references'].items()},
            fp64_analytic_scalar_finite=finite,
            fp64_analytic_scalar_max_relative_l2=max(relative) if finite and relative else None,
            t_raw_finite_differences=[{k: v[k] for k in ('power', 'central_difference', 'absolute_error', 'finite')}
                                      for v in t_fd['sweep']],
            all_cpu_amp_reproductions_bitwise=all(v['cpu_amp_reproduction']['bitwise_equal'] for v in case['saved_arms']),
            saved_t_raw=[dict(reduction=arm['reduction'], power=arm['power'],
                values={role: {k: comparisons['scalar_fp64']['t_raw'][k]
                               for k in ('observed_scalar', 'l2_error', 'finite')}
                        for role, comparisons in arm['saved_vs_references'].items()})
                for arm in case['saved_arms']]))
    return dict(schema=SCHEMA, analysis_complete=True, authorizes_training=False, changes_admission=False,
        adopts_alternative=False, full_80_case_admission=False, reference_is_mixed_precision_program=False,
        allocation=row['allocation'], cases=cases, limitations=LIMITATIONS)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--diagnostic', required=True, type=Path)
    parser.add_argument('--expected-job', required=True)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args(argv)
    directory = A.plain(args.diagnostic)
    request = A.authenticate_source(directory)
    target = A.report_path(directory, args.report, request)
    python = Path(request['python']).resolve(strict=True)
    if Path(sys.executable).resolve() != python:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
        return subprocess.run([request['python'], '-B', str(Path(__file__).resolve()),
            *(sys.argv[1:] if argv is None else argv)], env=env, check=False).returncode
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    root = directory / 'source'
    sys.path.insert(0, str(root))
    for name, module in tuple(sys.modules.items()):
        if name.startswith(('part_ev_', 'part_layerwise_')) and getattr(module, '__file__', None):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise ValueError('Project import escaped frozen diagnostic source')
    import torch
    torch.set_num_threads(2)
    P = importlib.import_module('part_ev_reciprocal_core_precision.protocol')
    C = importlib.import_module('part_ev_reciprocal_core_precision.compute')
    cli = importlib.import_module('part_ev_reciprocal_core_precision.cli')
    script_sha, helper_sha = A.sha(Path(__file__)), A.sha(_helper)
    report_sha = P.sha(directory / 'results/report.json')
    start = time.monotonic()
    print('Reconstructing the full saved diagnostic on CPU before reference investigation.', file=sys.stderr, flush=True)
    reviewed = cli.review(directory)
    if reviewed['allocation']['job'] != args.expected_job:
        raise ValueError('Unexpected diagnostic allocation')
    core = importlib.import_module('part_ev_reciprocal_refinement_v2.core_probe')
    row = analyze_archive(directory, P, C, core, reviewed, reviewed_report_sha256=report_sha)
    A.authenticate_source(directory)
    if A.sha(Path(__file__)) != script_sha or A.sha(_helper) != helper_sha:
        raise ValueError('Investigation/helper source changed during execution')
    row.update(seconds=time.monotonic() - start, runtime=dict(python=sys.version, torch=torch.__version__, device='cpu'))
    A.write_report(target, row)
    print(json.dumps(dict(summary(row), report=str(target), seconds=row['seconds']), indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
