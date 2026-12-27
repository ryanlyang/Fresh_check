"""Isolated CPU prerequisite; imported privately before frozen project imports."""
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def assess(stored, rebuilt, policy):
    flags = ('authorizes_training', 'changes_admission', 'adopts_alternative',
             'full_80_case_admission', 'reference_is_mixed_precision_program')
    if (stored.get('analysis_complete') is not True or stored.get('schema') != rebuilt['schema']
        or any(stored.get(k) is not False for k in flags)
        or any(stored.get(k) != rebuilt[k] for k in ('allocation', 'diagnostic', 'diagnostic_source_sha256',
                'request_sha256', 'diagnostic_report_sha256', 'investigation_source_sha256',
                'archive_helper_source_sha256', 'fixed_settings'))
        or len(stored.get('cases', [])) != len(rebuilt['cases'])):
        raise ValueError('Exact completed derivative investigation and reconstructed archive required')
    cases = []
    for old, new in zip(stored['cases'], rebuilt['cases']):
        if any(old.get(k) != new[k] for k in ('case', 'operands', 'mask', 'objective', 'references')):
            raise ValueError('Reference fingerprints changed; rerun the CPU derivative investigation on this host')
        comparisons = {}
        for name, row in new['scalar_fp32_vs_scalar_fp64'].items():
            limit = policy.BOUNDS['atol'] + policy.BOUNDS['rtol'] * row['reference_l2'] if row['finite'] else None
            ratio = row['l2_error'] / limit if limit else None
            comparisons[name] = dict(passed=ratio is not None and math.isfinite(ratio) and ratio <= 1,
                                     ratio=ratio, original_unit_limit=limit)
        fd = {}
        for row in new['finite_differences']:
            settings = policy.FD_READINESS
            power = settings['state_power' if row['leaf'] == 'state' else 'other_power']
            point = next(v for v in row['sweep'] if v['power'] == power)
            derivative = row['fp64_scalar_directional_derivative']
            limit = settings['atol'] + settings['rtol'] * abs(derivative) if derivative is not None else None
            fd[row['leaf']] = dict(power=power, absolute_error=point['absolute_error'], limit=limit,
                passed=point['finite'] and limit is not None and point['absolute_error'] <= limit)
        if set(comparisons) != set(policy.LEAVES) | {'force', 'output'} or set(fd) != set(policy.LEAVES):
            raise ValueError('All seven gradients, force/output and fixed directional checks required')
        cases.append(dict(case=new['case'], fp32_fp64=comparisons, directional_fp64=fd,
                          passed=all(v['passed'] for v in (*comparisons.values(), *fd.values()))))
    return dict(passed=bool(cases) and all(v['passed'] for v in cases), cases=cases,
                authorizes_training=False, changes_admission=False, adopts_alternative=False,
                scope='Readiness for a disposable FP32-core diagnostic only; no precision adoption or admission.')


def run(diagnostic, derivative_report):
    root = Path(__file__).resolve().parents[1]
    I = module('_reciprocal_derivative_prerequisite', root / 'scripts/investigate_part_ev_reciprocal_core_derivatives.py')
    K = module('_reciprocal_fp32_diagnostic_policy', Path(__file__).with_name('policy.py'))
    A = I.A
    diagnostic = A.plain(diagnostic)
    request = A.authenticate_source(diagnostic)
    report_path = A.plain(derivative_report)
    if report_path.parent != diagnostic.parent or report_path.is_relative_to(diagnostic):
        raise ValueError('Separate saved derivative sidecar required')
    if Path(sys.executable).resolve() != Path(request['python']).resolve(strict=True):
        raise ValueError('Use the recorded original interpreter for the prerequisite')
    report_sha = A.sha(report_path)
    stored = A.checked(report_path)
    if (stored.get('investigation_source_sha256') != A.sha(root / 'scripts/investigate_part_ev_reciprocal_core_derivatives.py')
        or stored.get('archive_helper_source_sha256') != A.sha(root / 'scripts/analyze_part_ev_reciprocal_core_traces.py')):
        raise ValueError('Use the same committed derivative investigator and archive helper as the saved sidecar')
    source = diagnostic / 'source'
    sys.path.insert(0, str(source))
    for name, value in tuple(sys.modules.items()):
        if name.startswith(('part_ev_', 'part_layerwise_')) and getattr(value, '__file__', None):
            if not Path(value.__file__).resolve().is_relative_to(source):
                raise ValueError('Prerequisite scientific import escaped original frozen source')
    import torch
    torch.set_num_threads(2)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    P = importlib.import_module('part_ev_reciprocal_core_precision.protocol')
    C = importlib.import_module('part_ev_reciprocal_core_precision.compute')
    cli = importlib.import_module('part_ev_reciprocal_core_precision.cli')
    report_before = P.sha(diagnostic / 'results/report.json')
    print('Reconstructing the complete saved diagnostic and two-case FP32/FP64 prerequisite on CPU.',
          file=sys.stderr, flush=True)
    reviewed = cli.review(diagnostic)
    core = importlib.import_module('part_ev_reciprocal_refinement_v2.core_probe')
    rebuilt = I.analyze_archive(diagnostic, P, C, core, reviewed, reviewed_report_sha256=report_before)
    result = assess(stored, rebuilt, K)
    A.authenticate_source(diagnostic)
    if A.sha(report_path) != report_sha:
        raise ValueError('Derivative sidecar changed during prerequisite review')
    result.update(schema=K.SCHEMA, original_diagnostic=str(diagnostic),
        original_diagnostic_source_sha256=request['source_sha256'], original_request_sha256=request['content_hash'],
        derivative_report=str(report_path), derivative_report_sha256=report_sha,
        original_report_sha256=report_before, allocation=reviewed['allocation'],
        frozen_review_summary=reviewed['summary'])
    return dict(result, content_hash=K.digest(result))
