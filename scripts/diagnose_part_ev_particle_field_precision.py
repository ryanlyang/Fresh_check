#!/usr/bin/env python3
"""Fixed-fixture precision localization; never admits, trains or submits a model."""
from contextlib import contextmanager
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ('current_amp', 'embed1_fp32', 'embed2_fp32', 'stem_fp32',
            'head_fp32', 'scores_fp32', 'values_fp32', 'fusion_fp32', 'ffn_fp32')
CASES = ((3, 618), (7, 1770))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_manifest(source):
    """Authenticate the whole original snapshot, without importing its controllers."""
    source = Path(source)
    if source.is_symlink():
        raise ValueError('Symlinked source is forbidden')
    manifest = source.parent / 'source_manifest.json'
    if not manifest.exists():
        if source.name == 'source':
            raise ValueError('Frozen source requires its original source_manifest.json')
        return None
    expected = json.loads(manifest.read_text(encoding='utf-8'))
    actual = {}
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('Frozen source symlink is forbidden')
        if path.is_file():
            actual[path.relative_to(source).as_posix()] = sha(path)
    if not actual or actual != expected:
        raise ValueError('Frozen source inventory/content differs from original manifest')
    return sha(manifest)


def source_modules(source, *, expected_manifest_sha256=None):
    source = Path(source).absolute()
    manifest = frozen_manifest(source)
    if expected_manifest_sha256 is not None and manifest != expected_manifest_sha256:
        raise ValueError('Source manifest differs from the diagnostic submission identity')
    source = source.resolve(strict=True)
    package = source / 'part_ev_particle_field'
    for name in ('model', 'fixtures', 'oracle', 'config', 'observations'):
        if not (package / (name + '.py')).is_file():
            raise ValueError('Complete particle-field source is required')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    modules = [importlib.import_module('part_ev_particle_field.' + name)
               for name in ('model', 'fixtures', 'oracle', 'config', 'observations')]
    for name, module in tuple(sys.modules.items()):
        if name.startswith('part_ev_'):
            file = getattr(module, '__file__', None)
            if file and not Path(file).resolve().is_relative_to(source):
                raise ValueError('Project modules already imported from another source; use a fresh process')
    hashes = {p.relative_to(source).as_posix(): sha(p) for p in sorted(package.glob('*.py'))}
    return modules, hashes, manifest


def comparison(actual, reference, rtol, atol):
    """Original elementwise arithmetic, retaining every failure instead of raising."""
    if actual is None or reference is None:
        return dict(passed=False, reason='missing_gradient')
    row = dict(shape=list(actual.shape), reference_shape=list(reference.shape),
               actual_dtype=str(actual.dtype), reference_dtype=str(reference.dtype), rtol=rtol, atol=atol)
    if actual.shape != reference.shape or not actual.numel():
        return dict(row, passed=False, reason='layout_or_empty')
    a, b = actual.detach().double().flatten(), reference.detach().double().flatten()
    finite = torch.isfinite(a) & torch.isfinite(b)
    if not bool(finite.all()):
        return dict(row, passed=False, reason='nonfinite', nonfinite_elements=int((~finite).sum()))
    error = (a - b).abs()
    ratio = error / (atol + rtol * b.abs())
    index = int(ratio.argmax())
    return dict(row, passed=bool((ratio <= 1).all()), elements=a.numel(), worst_flat_index=index,
                actual=float(a[index]), reference=float(b[index]), maximum_error=float(error.max()),
                maximum_tolerance_ratio=float(ratio[index]), outside_tolerance_count=int((ratio > 1).sum()),
                error_l2=float(error.norm()), reference_l2=float(b.norm()))


def parameter_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def selected_linear(name, profile):
    return ((profile == 'embed1_fp32' and name == 'embed1') or
            (profile == 'embed2_fp32' and name == 'embed2') or
            (profile == 'stem_fp32' and name in ('embed1', 'embed2')) or
            (profile == 'head_fp32' and name in ('classifier1', 'classifier2')) or
            (profile == 'scores_fp32' and (name.endswith('.score') or name == 'final_score')) or
            (profile == 'values_fp32' and name.endswith('.value')) or
            (profile == 'fusion_fp32' and name.endswith('.fusion')) or
            (profile == 'ffn_fp32' and name.endswith(('.up', '.gate', '.down'))))


@contextmanager
def precision_scope(model, profile):
    """Temporary counterfactuals only; FP32 parameters and their gradients stay connected."""
    if profile not in PROFILES:
        raise ValueError('Unknown diagnostic profile')
    changed = []
    try:
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and selected_linear(name, profile):
                changed.append((name, module, 'forward' in module.__dict__, module.__dict__.get('forward')))

                def forward(x, module=module):
                    with torch.autocast(x.device.type, enabled=False):
                        return F.linear(x.float(), module.weight, module.bias)

                module.forward = forward
        if profile != 'current_amp' and not changed:
            raise ValueError('Precision scope selected no linear modules')
        yield [name for name, *_ in changed]
    finally:
        for _, module, had_override, original in changed:
            if had_override:
                module.forward = original
            else:
                del module.forward


@contextmanager
def trace_modules(model):
    traces, handles = {}, []

    def capture(name):
        def hook(_module, _args, output):
            # Returning a tensor here would replace the real forward output.
            traces[name] = output.detach().cpu().clone()
        return hook

    try:
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) or type(module).__name__ in ('Block', 'Field', 'RMSNorm'):
                handles.append(module.register_forward_hook(capture(name)))
        yield traces
    finally:
        for handle in handles:
            handle.remove()


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, set):
        return [json_safe(v) for v in sorted(value)]
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    return value


def derivatives(logits, parameters, scales):
    weights = torch.arange(1, 11, device=logits.device, dtype=torch.float32)[None] / 10
    working = logits if logits.dtype == torch.float64 else logits.float()
    cotangent = (working * weights.to(working.dtype)).sum()
    labels = torch.tensor([0, 9], device=logits.device)
    loss = F.cross_entropy(logits.double() if logits.dtype == torch.float64 else logits.float(), labels)
    trials = []
    for index, scale in enumerate(scales):
        weighted = torch.autograd.grad(cotangent * scale, parameters, retain_graph=True, allow_unused=True)
        ce = torch.autograd.grad(loss * scale, parameters, retain_graph=index < len(scales) - 1, allow_unused=True)
        def unpack(values):
            return [None if v is None else (v.detach() / scale).cpu() for v in values]
        trials.append(dict(loss_scale=scale, cotangent=unpack(weighted), cross_entropy=unpack(ce),
                           gradient_dtypes=[None if v is None else str(v.dtype) for v in weighted]))
    return dict(logits=logits.detach().cpu(), loss=loss.detach().cpu(), trials=trials)


def execute(model, inputs, observations, *, amp, profile='current_amp', scales=(1.,)):
    sensitive = {}
    token = observations.PRECISION.set(sensitive)
    try:
        with precision_scope(model, profile) as selected, trace_modules(model) as traces:
            with torch.autocast(inputs[0].device.type, dtype=torch.float16, enabled=amp):
                logits = model.forward_core(*inputs)
        result = derivatives(logits, tuple(model.parameters()), scales)
        result.update(traces=traces, sensitive=json_safe(sensitive), fp32_linear_modules=selected)
        return result
    finally:
        observations.PRECISION.reset(token)


def compare_result(actual, reference, names, parity, *, amp, trial=0):
    prefix = 'amp_forward' if amp else 'active'
    gr_prefix = 'amp_gradient' if amp else 'active_gradient'
    value_bounds = parity[prefix + '_rtol'], parity[prefix + '_atol']
    gradient_bounds = parity[gr_prefix + '_rtol'], parity[gr_prefix + '_atol']
    row = dict(value=comparison(actual['logits'], reference['logits'], *value_bounds),
               cross_entropy_loss=comparison(actual['loss'], reference['loss'], *value_bounds),
               gradient_tensors=len(names), gradients={})
    for objective in ('cotangent', 'cross_entropy'):
        rows = {name: comparison(a, b, *gradient_bounds) for name, a, b in zip(
            names, actual['trials'][trial][objective], reference['trials'][0][objective])}
        failed = [name for name, item in rows.items() if not item['passed']]
        row['gradients'][objective] = dict(tensors=rows, failed_tensors=failed, all_passed=not failed)
    row['all_passed'] = (row['value']['passed'] and row['cross_entropy_loss']['passed'] and
                         all(v['all_passed'] for v in row['gradients'].values()))
    return row


def run(source=ROOT, *, device='cpu', profiles=PROFILES, scales=(1.,), progress=None,
        expected_manifest_sha256=None):
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda') or not profiles or len(set(profiles)) != len(profiles):
        raise ValueError('CPU/CUDA and distinct nonempty profiles are required')
    if profiles[0] != 'current_amp' or any(p not in PROFILES for p in profiles):
        raise ValueError('First profile must be current_amp, followed by known counterfactual scopes')
    scales = tuple(float(s) for s in scales)
    if not scales or any(not math.isfinite(s) or s <= 0 for s in scales):
        raise ValueError('Positive finite diagnostic loss scales are required')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA diagnostic requires an allocated GPU')
        device = torch.device('cuda', 0) if device.index is None else device
        torch.cuda.set_device(device)
    (models, fixtures, oracle, config, observations), hashes, manifest = source_modules(
        source, expected_manifest_sha256=expected_manifest_sha256)
    if expected_manifest_sha256 is not None and manifest != expected_manifest_sha256:
        raise ValueError('Source manifest differs from the diagnostic submission identity')
    report = dict(schema='particle_field_precision_diagnostic_v1', diagnostic_only=True,
                  authorizes_training=False, optimizer_updates=0, root_data_opened=False,
                  execution='actual_cuda' if device.type == 'cuda' else 'cpu_fp16_emulation_not_GPU_evidence',
                  source=str(Path(source).resolve()), source_sha256=hashes, source_manifest_sha256=manifest,
                  diagnostic_sha256=sha(__file__), torch_version=str(torch.__version__),
                  python=sys.version, cuda_version=torch.version.cuda,
                  weaver_version=importlib.metadata.version('weaver-core'),
                  gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  gpu_capability=list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None,
                  slurm_job_id=os.environ.get('SLURM_JOB_ID'), torch_threads=torch.get_num_threads(),
                  parity=dict(config.PARITY), declared_precision=config.SCIENCE['precision'],
                  admission_gradient_policy=getattr(config,'AMP_GRADIENT_POLICY',None),
                  comparison_measure='original_elementwise_diagnostic_not_v2_admission',
                  profiles=list(profiles), loss_scales=list(scales), cases=[])
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        for n, seed in CASES:
            model = models.build_model(seed=101, trim=False, checkpointed=False).to(device).eval()
            names = [name for name, _ in model.named_parameters()]
            count = sum(p.numel() for p in model.parameters())
            if count != 2458763 or len(names) != 227:
                raise ValueError('Full frozen particle-field topology is required')
            initial = parameter_digest(model)
            inputs = tuple(v.to(device) for v in fixtures.core(2, n, dtype=torch.float32, seed=seed))
            case = dict(n=n, seed=seed, parameters=count, gradient_tensors=len(names),
                        initial_parameter_sha256=initial, profiles={}, errors={})
            report['cases'].append(case)
            try:
                fp32 = execute(model, inputs, observations, amp=False)
                reference_params = {name: p.detach().double().clone().requires_grad_()
                                    for name, p in model.named_parameters()}
                with torch.autocast(device.type, enabled=False):
                    reference = oracle.model(inputs[0].double(), inputs[1].double(), inputs[2], reference_params)
                fp64 = derivatives(reference, tuple(reference_params.values()), (1.,))
                case['fp32_to_independent_fp64'] = compare_result(fp32, fp64, names, config.PARITY, amp=False)
                case['fp32_logits'] = fp32['logits'].tolist()
                case['independent_fp64_logits'] = fp64['logits'].tolist()
                del reference, reference_params
            except Exception as error:
                case['errors']['references'] = type(error).__name__ + ': ' + str(error)
                continue
            for profile in profiles:
                if progress:
                    progress(dict(n=n, seed=seed, profile=profile, status='collecting'))
                try:
                    actual = execute(model, inputs, observations, amp=True, profile=profile, scales=scales)
                    rows = [dict(loss_scale=scale,
                                 amp_to_fp32=compare_result(actual, fp32, names, config.PARITY, amp=True, trial=i),
                                 amp_to_independent_fp64=compare_result(actual, fp64, names, config.PARITY, amp=True, trial=i))
                            for i, scale in enumerate(scales)]
                    case['profiles'][profile] = dict(
                        counterfactual_precision_exception=profile != 'current_amp',
                        fp32_linear_modules=actual['fp32_linear_modules'], logits=actual['logits'].tolist(), trials=rows,
                        sensitive_dtypes_and_shapes=actual['sensitive'],
                        layer_comparison_note='Localization against original FP32 execution; these are not layer admission gates.',
                        layers_to_fp32={name: comparison(value, fp32['traces'][name], 2e-3, 2e-3)
                                        for name, value in actual['traces'].items()})
                    del actual
                except Exception as error:
                    case['errors'][profile] = type(error).__name__ + ': ' + str(error)
                finally:
                    if parameter_digest(model) != initial:
                        raise ValueError('Diagnostic changed model parameters or buffers')
            case['parameters_and_buffers_unchanged'] = parameter_digest(model) == initial
            del model, fp32, fp64
        if frozen_manifest(Path(source)) != manifest:
            raise ValueError('Source identity changed during diagnosis')
        if any(sha(Path(source) / name) != expected for name, expected in hashes.items()):
            raise ValueError('Particle-field source changed during diagnosis')
        report['diagnostic_complete'] = all(not c['errors'] and len(c['profiles']) == len(profiles) for c in report['cases'])
        report['baseline_comparisons_passed'] = report['diagnostic_complete'] and all(
            c['fp32_to_independent_fp64']['all_passed'] and all(
                t['amp_to_fp32']['all_passed'] and t['amp_to_independent_fp64']['all_passed']
                for t in c['profiles']['current_amp']['trials']) for c in report['cases'])
        return report
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark) = previous


def safe_output(path, source):
    path = Path(path).absolute()
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise ValueError('Diagnostic output cannot traverse a symlink')
    path = path.resolve()
    if path.exists():
        raise FileExistsError('Refuse to overwrite an existing diagnostic')
    source = Path(source).resolve()
    if (any(p in ('checkpoints', 'source') for p in path.parts) or
            path.is_relative_to(source / 'part_ev_particle_field') or
            ((source.parent / 'source_manifest.json').exists() and path.is_relative_to(source.parent))):
        raise ValueError('Write outside campaign and source directories')
    return path


def brief(report):
    cases = []
    for case in report['cases']:
        rows = {}
        for name, profile in case['profiles'].items():
            trial = profile['trials'][0]
            value = trial['amp_to_fp32']['value']
            rows[name] = dict(forward={key: value[key] for key in
                                      ('passed', 'actual', 'reference', 'maximum_error', 'maximum_tolerance_ratio')
                                      if key in value},
                              failed_gradients={key: len(v['failed_tensors'])
                                                for key, v in trial['amp_to_fp32']['gradients'].items()})
        cases.append(dict(n=case['n'], seed=case['seed'], profiles=rows, errors=case['errors']))
    return dict(execution=report['execution'], diagnostic_complete=report['diagnostic_complete'],
                baseline_comparisons_passed=report['baseline_comparisons_passed'], authorizes_training=False, cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, default=list(PROFILES))
    parser.add_argument('--scales', nargs='+', type=float, default=[1.])
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-manifest-sha256', help='Original manifest identity frozen by the diagnostic launcher')
    args = parser.parse_args(argv)
    path = safe_output(args.output, args.source)
    if args.threads < 1:
        parser.error('Positive thread count is required')
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        report = run(args.source, device=args.device, profiles=args.profiles, scales=args.scales,
                     expected_manifest_sha256=args.expected_manifest_sha256,
                     progress=lambda row: print(json.dumps(row), flush=True))
    finally:
        torch.set_num_threads(previous_threads)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(brief(report), output=str(path)), indent=2, allow_nan=False), flush=True)
    # Successful collection may contain failed comparisons. It never admits training.
    return 0 if report['diagnostic_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
