#!/usr/bin/env python3
"""One paired FP16-reduction diagnostic; no training or production admission."""
from contextlib import contextmanager
from copy import deepcopy
import argparse
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_forward_support():
    path = Path(__file__).with_name('diagnose_part_ev_particle_field_forward.py')
    spec = importlib.util.spec_from_file_location('_pf_reduction_pair_forward_support', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = load_forward_support()
CASES = F.CASES


def reduction_setting():
    value = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    if type(value) is not bool:
        raise ValueError('A boolean FP16 reduced-precision reduction setting is required')
    return value


@contextmanager
def reduction_scope(enabled):
    if type(enabled) is not bool:
        raise ValueError('Explicit boolean reduction setting required')
    before = reduction_setting()
    try:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = enabled
        if reduction_setting() is not enabled:
            raise ValueError('Requested reduction setting was not applied')
        yield
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = before
        if reduction_setting() is not before:
            raise ValueError('Original reduction setting was not restored')


def flag_name(enabled):
    return 'enabled' if enabled else 'disabled'


def compact_witness(row):
    return {k: v for k, v in row.items() if k not in
            ('worst_absolute_difference_witness', 'worst_ulp_witness', 'worst_ulp_same_as_absolute')}


def paired_kernel(func, args, kwargs, native, native_row, enabled):
    """Replay the identical actual operands; return diagnostics, never a replacement output."""
    if reduction_setting() is not enabled:
        raise ValueError('Native kernel was observed under the wrong reduction setting')
    bias, left, right = args[:3] if str(func) == 'aten.addmm.default' else (None, *args[:2])
    with torch.no_grad(), torch.autocast(left.device.type, enabled=False):
        with reduction_scope(not enabled):
            alternate_observed = reduction_setting()
            alternate = func(*args, **kwargs)
        with reduction_scope(enabled):
            repeated = func(*args, **kwargs)
        alternate_row = F.rounded_operator_witness(left, right, bias, alternate)
        if native_row['operand_sha256'] != alternate_row['operand_sha256']:
            raise ValueError('Operands changed during paired kernel replay')
        outputs = {flag_name(enabled): native, flag_name(not enabled): alternate}
        records = {flag_name(enabled): native_row, flag_name(not enabled): alternate_row}

        def selected_witness(kind):
            metric = 'maximum_fp16_ulp_distance' if kind == 'ulp' else 'maximum_error_to_rounded_reference'
            selected = max(records, key=lambda name: records[name][metric])
            record = records[selected]
            original = (record['worst_ulp_witness'] or record['worst_absolute_difference_witness']) if kind == 'ulp' else record['worst_absolute_difference_witness']
            witness = deepcopy(original)
            i, j = witness['row'], witness['column']
            witness.update(selected_under_reduction_setting=selected,
                enabled_actual=float(outputs['enabled'][i, j]), disabled_actual=float(outputs['disabled'][i, j]),
                absolute_product_sum=math.fsum([abs(x * y) for x, y in zip(witness['left'], witness['right'])] + [abs(witness['bias'])]))
            return witness

        return dict(native_arm_reduction_enabled=enabled, native_observed_flag=enabled,
            alternate_observed_flag=alternate_observed, actual_operand_rounding_authenticated=True,
            enabled=compact_witness(records['enabled']), disabled=compact_witness(records['disabled']),
            native_same_flag_repeat=F.error_summary(native, repeated),
            settings_output_difference=F.error_summary(outputs['enabled'], outputs['disabled']),
            worst_ulp_witness=selected_witness('ulp'), worst_absolute_witness=selected_witness('absolute'),
            note='Both settings use identical actual FP16 operands; this is not a production-setting recommendation.')


class PairedLinearObserver(F.LinearObserver):
    def __init__(self, enabled):
        super().__init__()
        self.enabled = enabled

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        tracked = bool(self.stack) and str(func) in ('aten.mm.default', 'aten.addmm.default')
        if tracked and reduction_setting() is not self.enabled:
            raise ValueError('Whole-model arm has an unexpected reduction setting')
        # Parent authenticates actual input/weight/bias rounding and computes the
        # independent rounded-operand witnesses. Native result is returned intact.
        result = super().__torch_dispatch__(func, types, args, kwargs)
        if tracked:
            name = self.stack[-1][0]
            row = paired_kernel(func, args, kwargs, result, self.rows[name], self.enabled)
            row['operator'] = str(func)
            self.rows[name] = row
        return result


def execute_arm(model, inputs, enabled):
    observer = PairedLinearObserver(enabled)
    with reduction_scope(enabled), F.D.trace_modules(model) as traces:
        with observer.attached(model), torch.enable_grad(), torch.autocast(inputs[0].device.type, dtype=torch.float16):
            logits = model.forward_core(*inputs).detach().cpu()
        with torch.enable_grad(), torch.autocast(inputs[0].device.type, dtype=torch.float16):
            repeated = model.forward_core(*inputs).detach().cpu()
    return dict(logits=logits, repeated=repeated, traces=traces, operators=observer.rows)


def vector_norm_diagnostic(actual, reference):
    if actual.shape != (2, 10) or reference.shape != (2, 10):
        raise ValueError('Two ten-class logit vectors required for per-jet norm diagnostics')
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(reference).all()):
        raise ValueError('Finite logits required for norm diagnostics')
    a, b = actual.detach().double().cpu(), reference.detach().double().cpu()
    rows = []
    for x, y in zip(a.tolist(), b.tolist()):
        error = math.sqrt(math.fsum((u - v) ** 2 for u, v in zip(x, y)))
        norm = math.sqrt(math.fsum(v * v for v in y))
        rows.append(dict(error_l2=error, reference_l2=norm, candidate_ratio=error / (.002 + .002 * norm)))
    return dict(candidate_only_not_admission=True, per_jet=rows, maximum_candidate_ratio=max(v['candidate_ratio'] for v in rows))


def operator_summary(rows):
    summary = {}
    for setting in ('enabled', 'disabled'):
        worst = max(rows, key=lambda name: rows[name][setting]['maximum_fp16_ulp_distance'], default=None)
        summary[setting] = dict(
            maximum_ulp=max((v[setting]['maximum_fp16_ulp_distance'] for v in rows.values()), default=None),
            maximum_absolute_error=max((v[setting]['maximum_error_to_rounded_reference'] for v in rows.values()), default=None),
            worst_ulp_operator=worst,
            kernels_with_elements_more_than_one_ulp=sum(v[setting]['elements_more_than_one_ulp'] > 0 for v in rows.values()),
            elements_more_than_one_ulp=sum(v[setting]['elements_more_than_one_ulp'] for v in rows.values()))
    summary['same_flag_repeats_exact'] = all(v['native_same_flag_repeat']['exact'] for v in rows.values())
    return summary


def run(source=ROOT, *, device='cpu', cases=CASES, expected_manifest_sha256=None, progress=None, case_sink=None):
    start = time.monotonic(); cases = tuple(cases)
    if not cases or len(set(cases)) != len(cases) or any(c not in CASES for c in cases):
        raise ValueError('Use distinct cases from the fixed forward population')
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('CPU logic/emulation or allocated A100 only')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('Allocate one A100 before executing this check')
        device = torch.device('cuda', 0) if device.index is None else device
        torch.cuda.set_device(device)
        if 'A100' not in torch.cuda.get_device_name(device):
            raise ValueError('This diagnostic is scoped to A100 execution')
    (models, fixtures, oracle, config, _), hashes, manifest = F.D.source_modules(
        source, expected_manifest_sha256=expected_manifest_sha256)
    original_reduction = reduction_setting()
    original_flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    report = dict(schema='particle_field_reduction_pair_v1', diagnostic_only=True, authorizes_training=False,
        optimizer_updates=0, backward_calls=0, root_data_opened=False,
        execution='actual_A100' if device.type == 'cuda' else 'cpu_logic_and_fp16_emulation_not_A100_evidence',
        source=str(Path(source).resolve()), source_sha256=hashes, source_manifest_sha256=manifest,
        diagnostic_sha256=F.D.sha(__file__), forward_support_sha256=F.D.sha(F.__file__),
        precision_support_sha256=F.D.sha(F.D.__file__), torch_version=str(torch.__version__),
        python=sys.version, cuda_version=torch.version.cuda, weaver_version=importlib.metadata.version('weaver-core'),
        gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        gpu_total_memory=torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None,
        gpu_capability=list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), seed=101, declared_precision=config.SCIENCE['precision'],
        parity=dict(config.PARITY), admission_gradient_policy=getattr(config, 'AMP_GRADIENT_POLICY', None),
        reduction_on_entry=original_reduction,
        untouched_backend_settings=dict(allow_fp16_accumulation=getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
        requested_cases=[list(v) for v in cases], full_predeclared_population_checked=cases == CASES,
        arm_order='enabled_first_on_even_case_index_disabled_first_on_odd', cases=[])
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        model = models.build_model(seed=101, trim=False, checkpointed=False).to(device).eval()
        names = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
        if len(names) != 77 or len(list(model.parameters())) != 227 or sum(p.numel() for p in model.parameters()) != 2458763:
            raise ValueError('Full original particle-field topology required')
        initial = F.D.parameter_digest(model); report['initial_parameter_sha256'] = initial
        for index, (n, seed) in enumerate(cases):
            began = time.monotonic(); order = (True, False) if index % 2 == 0 else (False, True)
            case = dict(n=n, seed=seed, arm_order=[flag_name(v) for v in order], errors=[], arms={})
            report['cases'].append(case)
            try:
                inputs = tuple(v.to(device) for v in fixtures.core(2, n, dtype=torch.float32, seed=seed))
                case['input_sha256'] = {key: F.operand_digest(v) for key, v in zip(('ordinary', 'momentum', 'valid'), inputs)}
                fp32 = F.execute(model, inputs, amp=False)
                case['fp32_logits'] = fp32['logits'].tolist()
                with F.rounded_linear_replay(model):
                    replay = F.execute(model, inputs, amp=True)
                case['rounded_replay_to_fp32'] = F.error_summary(replay['logits'], fp32['logits'])
                case['rounded_replay_candidate_norm'] = vector_norm_diagnostic(replay['logits'], fp32['logits'])
                exact = None
                if (n, seed) in F.TINY_ORACLE_CASES:
                    with torch.no_grad(), torch.autocast(device.type, enabled=False):
                        parameters = {name: p.detach().double() for name, p in model.named_parameters()}
                        exact = oracle.model(inputs[0].double(), inputs[1].double(), inputs[2], parameters).cpu()
                    case['fp32_to_independent_fp64'] = F.D.comparison(fp32['logits'], exact, 2e-5, 2e-6)
                    del parameters
                native_outputs = {}
                for enabled in order:
                    name = flag_name(enabled)
                    if progress:
                        progress(dict(n=n, seed=seed, arm=name, stage='collecting'))
                    result = execute_arm(model, inputs, enabled)
                    if set(result['operators']) != names:
                        raise ValueError('Missing matching-operand pairs for full linear inventory')
                    if F.D.parameter_digest(model) != initial or any(p.grad is not None for p in model.parameters()):
                        raise ValueError('Paired arm altered weights/buffers or populated gradients')
                    arm = dict(reduction_enabled=enabled, logits=result['logits'].tolist(),
                        native_to_fp32=F.error_summary(result['logits'], fp32['logits']),
                        native_to_rounded_replay=F.error_summary(result['logits'], replay['logits']),
                        observed_to_unobserved_repeat=F.error_summary(result['logits'], result['repeated']),
                        candidate_norm_to_fp32=vector_norm_diagnostic(result['logits'], fp32['logits']),
                        operator_pairs=result['operators'], matching_operand_summary=operator_summary(result['operators']),
                        layers_to_fp32={key: F.error_summary(v, fp32['traces'][key]) for key, v in result['traces'].items()},
                        parameters_and_buffers_unchanged=True, parameter_gradients_unpopulated=True)
                    if exact is not None:
                        arm['native_to_independent_fp64'] = F.D.comparison(result['logits'], exact, .002, .002)
                        arm['candidate_norm_to_independent_fp64'] = vector_norm_diagnostic(result['logits'], exact)
                    case['arms'][name] = arm; native_outputs[name] = result['logits']
                    del result
                case['whole_model_enabled_vs_disabled'] = F.error_summary(native_outputs['enabled'], native_outputs['disabled'])
                del fp32, replay, exact, native_outputs, inputs
            except Exception as error:
                case['errors'].append(type(error).__name__ + ': ' + str(error))
            finally:
                case['reduction_restored_to_entry'] = reduction_setting() is original_reduction
                case['parameters_and_buffers_unchanged'] = F.D.parameter_digest(model) == initial
                case['parameter_gradients_unpopulated'] = all(p.grad is None for p in model.parameters())
                if not all(case[k] for k in ('reduction_restored_to_entry', 'parameters_and_buffers_unchanged', 'parameter_gradients_unpopulated')):
                    raise ValueError('Paired diagnostic failed to restore state')
            case['seconds'] = time.monotonic() - began
            if case_sink:
                case_sink(case)
        if F.D.frozen_manifest(Path(source)) != manifest or any(F.D.sha(Path(source) / key) != v for key, v in hashes.items()):
            raise ValueError('Source changed during paired diagnosis')
        report['diagnostic_complete'] = all(not c['errors'] and set(c['arms']) == {'enabled', 'disabled'} for c in report['cases'])
        report['reduction_restored_to_entry'] = reduction_setting() is original_reduction
        report['comparisons_are_descriptive_not_admission'] = True
        report['seconds'] = time.monotonic() - start
        return report
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = original_reduction
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = original_flags


def brief(report):
    rows = []
    for case in report['cases']:
        arms = {}
        for name, arm in case['arms'].items():
            arms[name] = dict(forward_ratio=arm['native_to_fp32'].get('maximum_tolerance_ratio'),
                candidate_norm_ratio=arm['candidate_norm_to_fp32']['maximum_candidate_ratio'],
                native_repeat_exact=arm['observed_to_unobserved_repeat'].get('exact'),
                matching_operands=arm['matching_operand_summary'])
        rows.append(dict(n=case['n'], seed=case['seed'], errors=case['errors'], arms=arms))
    return dict(execution=report['execution'], diagnostic_complete=report['diagnostic_complete'],
        reduction_on_entry=report['reduction_on_entry'], reduction_restored_to_entry=report['reduction_restored_to_entry'],
        authorizes_training=False, cases=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--expected-manifest-sha256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    path = F.D.safe_output(args.output, args.source)
    if args.threads < 1:
        parser.error('Positive thread count required')
    path.parent.mkdir(parents=True, exist_ok=True); case_directory = path.parent / 'cases'; case_directory.mkdir(exist_ok=False)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        report = run(args.source, device=args.device, expected_manifest_sha256=args.expected_manifest_sha256,
            progress=lambda row: print(json.dumps(row), flush=True),
            case_sink=lambda row: F.write_new_json(case_directory / f"n{row['n']}_s{row['seed']}.json", row))
    finally:
        torch.set_num_threads(previous)
    F.write_new_json(path, report)
    print(json.dumps(dict(brief(report), output=str(path)), indent=2, allow_nan=False), flush=True)
    return 0 if report['diagnostic_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
