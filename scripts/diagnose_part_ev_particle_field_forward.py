#!/usr/bin/env python3
"""Forward-only rounded-operand/propagation diagnosis; never admits or trains."""
from contextlib import contextmanager
import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple((n, seed) for n in (1, 2, 3, 7, 17, 65, 97, 128) for seed in (618, 1770))
TINY_ORACLE_CASES = ((3, 618), (7, 1770))


def load_support():
    # A launcher freezes this exact sibling beside the standalone diagnostic.
    path = Path(__file__).with_name('diagnose_part_ev_particle_field_precision.py')
    spec = importlib.util.spec_from_file_location('_pf_forward_precision_support', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load_support()


def error_summary(actual, reference):
    row = D.comparison(actual, reference, .002, .002)
    if row.get('reason'):
        return row
    row['exact'] = bool(torch.equal(actual, reference))
    row['note'] = 'Original logit-scale comparison; internal observations are not admission gates.'
    return row


def half_ulp_distance(actual, reference):
    if actual.dtype != torch.float16 or reference.dtype != torch.float16 or actual.shape != reference.shape:
        raise ValueError('Equal-shaped FP16 arrays required for ULP distances')
    def ordered(x):
        a = x.detach().cpu().contiguous().numpy()
        if not np.isfinite(a).all():
            raise ValueError('Finite FP16 ULP operands required')
        bits = a.view(np.uint16).astype(np.int32)
        return np.where(bits & 0x8000, 0x8000 - (bits & 0x7fff), 0x8000 + bits)
    return np.abs(ordered(actual) - ordered(reference))


def operand_digest(value):
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()


def rounded_operator_witness(left, right, bias, actual):
    """FP64 dot products on actual FP16 operands, plus a CPU-fsum witness."""
    operands = (left, right, actual) + (() if bias is None else (bias,))
    if any(v.dtype != torch.float16 for v in operands):
        raise ValueError('Observed linear kernel operands/output must be FP16')
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0] or
            actual.shape != (left.shape[0], right.shape[1]) or
            (bias is not None and bias.shape != (right.shape[1],))):
        raise ValueError('Unsupported linear GEMM layout')
    if not all(bool(torch.isfinite(v).all()) for v in operands):
        raise ValueError('Nonfinite linear GEMM operands/output')
    with torch.no_grad(), torch.autocast(left.device.type, enabled=False):
        reference = left.double() @ right.double()
        if bias is not None:
            reference = reference + bias.double()
        rounded = reference.to(torch.float16)
        if not bool(torch.isfinite(rounded).all()):
            raise ValueError('Rounded FP64 reference overflows FP16')
        delta = (actual.double() - rounded.double()).abs()
        flat = int(delta.flatten().argmax())
        i, j = divmod(flat, actual.shape[1])
        ulps = half_ulp_distance(actual, rounded)
        ui, uj = divmod(int(ulps.argmax()), actual.shape[1])
        def witness(row, column):
            x = left[row].detach().double().cpu().tolist()
            w = right[:, column].detach().double().cpu().tolist()
            b = 0. if bias is None else float(bias[column])
            fsum = math.fsum([a * c for a, c in zip(x, w)] + [b])
            return dict(row=row, column=column, left=x, right=w, bias=b,
                actual=float(actual[row, column]), fp64=float(reference[row, column]),
                rounded_reference=float(rounded[row, column]), cpu_fsum=fsum,
                fp64_minus_cpu_fsum=float(reference[row, column]) - fsum)
        return dict(
            operator_reference='FP64_accumulation_of_observed_FP16_operands_then_FP16_rounding',
            shape=list(actual.shape), contraction_length=left.shape[1],
            operand_dtypes=[str(v.dtype) for v in (left, right)] + ([] if bias is None else [str(bias.dtype)]),
            output_dtype=str(actual.dtype),
            operand_sha256=dict(left=operand_digest(left), right=operand_digest(right),
                                bias=None if bias is None else operand_digest(bias)),
            maximum_error_to_unrounded_fp64=float((actual.double() - reference).abs().max()),
            maximum_error_from_final_fp16_rounding=float((rounded.double() - reference).abs().max()),
            maximum_error_to_rounded_reference=float(delta.max()),
            maximum_fp16_ulp_distance=int(ulps.max()), unequal_elements=int(np.count_nonzero(ulps)),
            elements_more_than_one_ulp=int(np.count_nonzero(ulps > 1)),
            worst_absolute_difference_witness=witness(i, j),
            worst_ulp_same_as_absolute=(ui, uj) == (i, j),
            worst_ulp_witness=None if (ui, uj) == (i, j) else witness(ui, uj),
            note='Descriptive local reference; ULP counts do not define a new admission threshold.')


class LinearObserver(TorchDispatchMode):
    """Observe native operators at matching inputs; return native results untouched."""
    def __init__(self):
        super().__init__()
        self.stack = []
        self.rows = {}

    @contextmanager
    def attached(self, model):
        handles = []
        def before(name):
            def hook(module, args):
                self.stack.append((name, module, args[0]))
            return hook
        def after(name):
            def hook(_module, _args, _out):
                current = self.stack.pop()
                if current[0] != name:
                    raise ValueError('Linear observation stack mismatch')
                # No return value: never replace a module output.
            return hook
        try:
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    handles.append(module.register_forward_pre_hook(before(name)))
                    handles.append(module.register_forward_hook(after(name), always_call=True))
            with self:
                yield self
        finally:
            for handle in handles:
                handle.remove()
            self.stack.clear()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        result = func(*args, **kwargs)
        if self.stack and str(func) in ('aten.mm.default', 'aten.addmm.default'):
            name, module, supplied = self.stack[-1]
            if name in self.rows:
                raise ValueError('Multiple GEMMs in one linear module need explicit observation support')
            bias, left, right = args[:3] if str(func) == 'aten.addmm.default' else (None, *args[:2])
            if kwargs.get('alpha', 1) != 1 or kwargs.get('beta', 1) != 1:
                raise ValueError('Unexpected linear alpha/beta')
            with torch.no_grad(), torch.autocast(left.device.type, enabled=False):
                expected_left = supplied.detach().to(torch.float16).reshape(-1, module.in_features)
                expected_right = module.weight.detach().to(torch.float16).t()
                expected_bias = None if module.bias is None else module.bias.detach().to(torch.float16)
                if not torch.equal(left, expected_left) or not torch.equal(right, expected_right):
                    raise ValueError('Actual GEMM operands differ from the declared FP16 rounding')
                if (bias is None) != (expected_bias is None) or (bias is not None and not torch.equal(bias, expected_bias)):
                    raise ValueError('Unsupported separate-bias linear path or changed bias operands')
                row = rounded_operator_witness(left, right, bias, result)
            row.update(operator=str(func), actual_operand_rounding_authenticated=True)
            self.rows[name] = row
        return result


@contextmanager
def capture_block_inputs(model):
    captured, handles = {}, []
    def before(index):
        def hook(_module, args):
            captured[index] = tuple(v.detach().clone() for v in args)
        return hook
    try:
        for index, block in enumerate(model.blocks):
            handles.append(block.register_forward_pre_hook(before(index)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def rounded_linear_replay(model):
    """Diagnostic reference only; no source/model precision policy is modified."""
    originals = []
    try:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                originals.append((module, 'forward' in module.__dict__, module.__dict__.get('forward')))
                def forward(value, module=module):
                    with torch.autocast(value.device.type, enabled=False):
                        x = value.to(torch.float16).double()
                        weight = module.weight.to(torch.float16).double()
                        bias = None if module.bias is None else module.bias.to(torch.float16).double()
                        return F.linear(x, weight, bias).to(torch.float16)
                module.forward = forward
        yield
    finally:
        for module, had_override, original in originals:
            if had_override:
                module.forward = original
            else:
                del module.forward


def relative_error(actual, reference):
    delta = (actual.detach().double() - reference.detach().double()).norm().item()
    norm = reference.detach().double().norm().item()
    return dict(error_l2=delta, reference_l2=norm, relative_l2=delta / norm if norm else None)


def execute(model, inputs, *, amp, observe=False):
    observer = LinearObserver()
    with D.trace_modules(model) as traces, capture_block_inputs(model) as block_inputs:
        if observe:
            with observer.attached(model), torch.enable_grad(), torch.autocast(inputs[0].device.type, dtype=torch.float16, enabled=amp):
                logits = model.forward_core(*inputs).detach()
        else:
            with torch.enable_grad(), torch.autocast(inputs[0].device.type, dtype=torch.float16, enabled=amp):
                logits = model.forward_core(*inputs).detach()
    return dict(logits=logits.cpu(), traces=traces, block_inputs=block_inputs, operators=observer.rows)


def block_propagation(model, fp32, amp, device):
    rows = []
    for index, block in enumerate(model.blocks):
        shared = fp32['block_inputs'][index]
        with torch.enable_grad(), torch.autocast(device.type, enabled=False):
            repeat = block(*shared).detach().cpu()
        expected = fp32['traces'][f'blocks.{index}']
        with torch.enable_grad(), torch.autocast(device.type, dtype=torch.float16):
            local = block(*shared).detach().cpu()
        before = relative_error(amp['block_inputs'][index][0], shared[0])
        normalized = relative_error(amp['traces'][f'blocks.{index}.norm1'], fp32['traces'][f'blocks.{index}.norm1'])
        amplification = normalized['relative_l2'] / before['relative_l2'] if before['relative_l2'] else None
        rows.append(dict(block=index, same_fp32_input_repeat_exact=bool(torch.equal(repeat, expected)),
            fp32_repeat_to_full_reference=D.comparison(repeat, expected, 2e-5, 2e-6),
            local_amp_vs_fp32_same_input=error_summary(local, repeat),
            accumulated_amp_vs_fp32=error_summary(amp['traces'][f'blocks.{index}'], expected),
            entering_state_error=before, normalization_output_error=normalized,
            observed_relative_normalization_amplification=amplification,
            note='Observed perturbation amplification, not a global condition-number bound or a layer gate.'))
    return rows


def run(source=ROOT, *, device='cpu', cases=CASES, expected_manifest_sha256=None, progress=None, case_sink=None,gpu_family='A100'):
    started = time.monotonic()
    cases = tuple(cases)
    if not cases or len(set(cases)) != len(cases) or any(c not in CASES for c in cases):
        raise ValueError('Use distinct cases from the fixed diagnostic population')
    device = torch.device(device)
    if gpu_family not in ('A100','GH200'):raise ValueError('Explicit supported diagnostic GPU family required')
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('CPU emulation or allocated CUDA only')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('Allocate one '+gpu_family+' before CUDA diagnosis')
        device = torch.device('cuda', 0) if device.index is None else device
        torch.cuda.set_device(device)
        if gpu_family not in torch.cuda.get_device_name(device):
            raise ValueError('This diagnostic requires the declared '+gpu_family+' GPU')
        if gpu_family=='GH200' and (torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(device)!=(9,0)):
            raise ValueError('Exactly one visible GH200 with capability 9.0 is required')
        if gpu_family=='GH200' and torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not True:
            raise ValueError('The original FP16 reduced-precision reduction setting must remain True')
    (models, fixtures, oracle, config, observations), hashes, manifest = D.source_modules(
        source, expected_manifest_sha256=expected_manifest_sha256)
    report = dict(schema='particle_field_forward_diagnostic_v1', diagnostic_only=True, authorizes_training=False,
        optimizer_updates=0, backward_calls=0, root_data_opened=False,
        execution='actual_'+gpu_family if device.type == 'cuda' else 'cpu_fp16_emulation_not_GPU_evidence',
        requested_gpu_family=gpu_family,
        source=str(Path(source).resolve()), source_sha256=hashes, source_manifest_sha256=manifest,
        diagnostic_sha256=D.sha(__file__), support_sha256=D.sha(D.__file__),
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda, python=sys.version,
        weaver_version=importlib.metadata.version('weaver-core'), numpy_version=np.__version__,
        cudnn_version=torch.backends.cudnn.version(),
        gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        gpu_total_memory=torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None,
        gpu_capability=list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), declared_precision=config.SCIENCE['precision'],
        admission_gradient_policy=getattr(config, 'AMP_GRADIENT_POLICY', None),
        parity=dict(config.PARITY), seed=101, requested_cases=[list(c) for c in cases],
        full_predeclared_population_checked=cases == CASES, model_mode='eval_trim_false_checkpoint_false_grad_enabled_no_backward',
        native_backend_settings=dict(allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            allow_fp16_accumulation=getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled()), cases=[])
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        model = models.build_model(seed=101, trim=False, checkpointed=False).to(device).eval()
        names = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
        if sum(p.numel() for p in model.parameters()) != 2458763 or len(list(model.parameters())) != 227 or len(names) != 77:
            raise ValueError('Full original particle-field topology required')
        initial = D.parameter_digest(model)
        report['initial_parameter_sha256'] = initial
        for n, seed in cases:
            case_started = time.monotonic()
            row = dict(n=n, seed=seed, errors=[])
            report['cases'].append(row)
            if progress:
                progress(dict(n=n, seed=seed, stage='collecting'))
            try:
                inputs = tuple(v.to(device) for v in fixtures.core(2, n, dtype=torch.float32, seed=seed))
                row['input_sha256'] = {name: operand_digest(v) for name, v in zip(('ordinary', 'momentum', 'valid'), inputs)}
                fp32 = execute(model, inputs, amp=False)
                amp = execute(model, inputs, amp=True, observe=True)
                if set(amp['operators']) != names:
                    raise ValueError('Missing actual linear GEMMs')
                with torch.enable_grad(), torch.autocast(device.type, dtype=torch.float16):
                    repeated = model.forward_core(*inputs).detach().cpu()
                with rounded_linear_replay(model):
                    replay = execute(model, inputs, amp=True)
                row.update(native_amp_to_fp32=error_summary(amp['logits'], fp32['logits']),
                    observed_amp_to_unobserved_repeat=error_summary(amp['logits'], repeated),
                    native_amp_to_rounded_linear_replay=error_summary(amp['logits'], replay['logits']),
                    rounded_linear_replay_to_fp32=error_summary(replay['logits'], fp32['logits']),
                    fp32_logits=fp32['logits'].tolist(), native_amp_logits=amp['logits'].tolist(),
                    rounded_linear_replay_logits=replay['logits'].tolist(),
                    rounded_linear_replay_is_diagnostic_precision_counterfactual=True,
                    operators=amp['operators'], linear_modules=len(names),
                    layers_to_fp32={name: error_summary(value, fp32['traces'][name]) for name, value in amp['traces'].items()},
                    block_propagation=block_propagation(model, fp32, amp, device))
                if (n, seed) in TINY_ORACLE_CASES:
                    with torch.no_grad(), torch.autocast(device.type, enabled=False):
                        parameters = {name: value.detach().double() for name, value in model.named_parameters()}
                        exact = oracle.model(inputs[0].double(), inputs[1].double(), inputs[2], parameters).cpu()
                    row['fp32_to_independent_fp64'] = D.comparison(fp32['logits'], exact, 2e-5, 2e-6)
                    row['native_amp_to_independent_fp64'] = D.comparison(amp['logits'], exact, .002, .002)
                    del parameters, exact
                del fp32, amp, replay, repeated, inputs
            except Exception as error:
                row['errors'].append(type(error).__name__ + ': ' + str(error))
            finally:
                row['parameters_and_buffers_unchanged'] = D.parameter_digest(model) == initial
                row['parameter_gradients_unpopulated'] = all(p.grad is None for p in model.parameters())
                if not row['parameters_and_buffers_unchanged']:
                    raise ValueError('Diagnostic changed model state')
                if not row['parameter_gradients_unpopulated']:
                    raise ValueError('Forward-only diagnostic populated parameter gradients')
            row['seconds'] = time.monotonic() - case_started
            if case_sink:
                case_sink(row)
        if D.frozen_manifest(Path(source)) != manifest or any(D.sha(Path(source) / name) != h for name, h in hashes.items()):
            raise ValueError('Source changed during forward diagnosis')
        report['diagnostic_complete'] = all(not c['errors'] for c in report['cases'])
        report['comparisons_are_descriptive_not_admission'] = True
        report['seconds'] = time.monotonic() - started
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = previous


def write_new_json(path, row):
    path = Path(path)
    if path.exists():
        raise FileExistsError('Never overwrite diagnostic evidence')
    encoded = json.dumps(row, indent=2, allow_nan=False) + '\n'
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def brief(report):
    rows = []
    for case in report['cases']:
        operators = case.get('operators', {})
        worst = max(operators, key=lambda name: operators[name]['maximum_fp16_ulp_distance'], default=None)
        rows.append(dict(n=case['n'], seed=case['seed'], errors=case['errors'],
            native_forward_ratio=case.get('native_amp_to_fp32', {}).get('maximum_tolerance_ratio'),
            rounded_replay_forward_ratio=case.get('rounded_linear_replay_to_fp32', {}).get('maximum_tolerance_ratio'),
            native_to_replay_maximum_error=case.get('native_amp_to_rounded_linear_replay', {}).get('maximum_error'),
            maximum_local_ulp=max((v['maximum_fp16_ulp_distance'] for v in operators.values()), default=None),
            worst_ulp_operator=worst,
            maximum_local_absolute_error=max((v['maximum_error_to_rounded_reference'] for v in operators.values()), default=None),
            observed_native_repeat_exact=case.get('observed_amp_to_unobserved_repeat', {}).get('exact'),
            fp32_oracle_ratio=case.get('fp32_to_independent_fp64', {}).get('maximum_tolerance_ratio')))
    return dict(execution=report['execution'], diagnostic_complete=report['diagnostic_complete'],
                authorizes_training=False, cases=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--gpu-family',choices=('A100','GH200'),default='A100')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--expected-manifest-sha256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    path = D.safe_output(args.output, args.source)
    if args.threads < 1:
        parser.error('Positive thread count required')
    path.parent.mkdir(parents=True, exist_ok=True)
    case_directory = path.parent / 'cases'
    case_directory.mkdir(exist_ok=False)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        report = run(args.source, device=args.device, expected_manifest_sha256=args.expected_manifest_sha256,gpu_family=args.gpu_family,
            progress=lambda row: print(json.dumps(row), flush=True),
            case_sink=lambda row: write_new_json(case_directory / f"n{row['n']}_s{row['seed']}.json", row))
    finally:
        torch.set_num_threads(previous_threads)
    write_new_json(path, report)
    print(json.dumps(dict(brief(report), output=str(path)), indent=2, allow_nan=False), flush=True)
    return 0 if report['diagnostic_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
