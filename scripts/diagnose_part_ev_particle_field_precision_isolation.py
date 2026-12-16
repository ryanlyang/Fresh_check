#!/usr/bin/env python3
"""Four fixed forward-only precision counterfactuals on original frozen source."""
from contextlib import contextmanager
import argparse
import hashlib
import importlib.metadata
import importlib.util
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


def sibling(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = sibling('part_ev_particle_field_precision_isolation_policy.py', '_pf_isolation_policy')
D = sibling('diagnose_part_ev_particle_field_precision.py', '_pf_isolation_support')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tensor_hash(value):
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(str((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()


def input_hashes(inputs):
    return {n: tensor_hash(v) for n, v in zip(('ordinary', 'momentum', 'valid'), inputs)}


def per_jet(actual, reference):
    """Same v3 arithmetic on raw outputs; counterfactual dtypes are NOT admitted."""
    require(actual.shape == reference.shape == (2, 10), 'Two complete ten-class vectors required')
    require(actual.dtype in (torch.float16, torch.float32) and reference.dtype in (torch.float32, torch.float64),
            'Raw profile/reference output dtypes required')
    a, b = actual.detach().double().cpu().numpy(), reference.detach().double().cpu().numpy()
    require(np.isfinite(a).all() and np.isfinite(b).all(), 'Finite raw logits required')
    rows = []
    for x, y in zip(a, b):
        e = x-y
        es = math.fsum((e*e).tolist()); rs = math.fsum((y*y).tolist())
        error = math.sqrt(es); norm = math.sqrt(rs); limit = .002 + .002*norm
        rows.append(dict(error_square_sum=es, reference_square_sum=rs, error_l2=error,
            reference_l2=norm, limit=limit, maximum_tolerance_ratio=error/limit, criterion_met=error <= limit))
    return dict(measure='unchanged_per_jet_v3_arithmetic_diagnostic_only', rtol=.002, atol=.002,
        actual_dtype=str(actual.dtype), reference_dtype=str(reference.dtype), per_jet=rows,
        maximum_tolerance_ratio=max(v['maximum_tolerance_ratio'] for v in rows),
        criterion_met=all(v['criterion_met'] for v in rows), authorizes_training=False,
        legacy_elementwise=D.comparison(actual, reference, .002, .002))


@contextmanager
def precision_scope(model, profile):
    require(profile in P.PROFILES, 'Use the four fixed diagnostic profiles')
    modules = dict(model.named_modules()); changed = []
    try:
        for name in P.PROFILES[profile]:
            module = modules[name]
            require(type(module) is torch.nn.Linear and module.weight.dtype == torch.float32,
                    'Original FP32-master linear required: ' + name)
            changed.append((module, 'forward' in module.__dict__, module.__dict__.get('forward')))
            def forward(value, module=module):
                with torch.autocast(value.device.type, enabled=False):
                    return F.linear(value.float(), module.weight, module.bias)
            module.forward = forward
        yield
    finally:
        for module, existed, original in reversed(changed):
            if existed:
                module.forward = original
            else:
                del module.forward


class LinearAudit(TorchDispatchMode):
    """Observe matching actual operands/dtypes of every linear and exact GELU."""
    def __init__(self, model, profile, amp):
        super().__init__()
        self.modules = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
        self.selected = set(P.PROFILES[profile]); self.amp = amp
        self.stack = []; self.last = None; self.rows = {}; self.gelus = {}

    def wanted(self, name):
        return torch.float32 if not self.amp or name in self.selected else torch.float16

    @contextmanager
    def attached(self):
        handles = []
        def before(name):
            def hook(module, args): self.stack.append((name, module, args[0]))
            return hook
        def after(name):
            def hook(_module, _args, _output):
                require(self.stack and self.stack.pop()[0] == name, 'Linear audit stack mismatch')
                self.last = name
            return hook
        try:
            for name, module in self.modules.items():
                handles.append(module.register_forward_pre_hook(before(name)))
                handles.append(module.register_forward_hook(after(name), always_call=True))
            with self: yield
        finally:
            for handle in handles: handle.remove()
            self.stack.clear()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        result = func(*args, **kwargs)
        if self.stack and str(func) in ('aten.mm.default', 'aten.addmm.default'):
            name, module, supplied = self.stack[-1]
            require(name not in self.rows, 'Exactly one observed GEMM per original linear required')
            bias, left, right = args[:3] if str(func) == 'aten.addmm.default' else (None, *args[:2])
            dtype = self.wanted(name)
            require(kwargs.get('alpha', 1) == kwargs.get('beta', 1) == 1, 'Original linear alpha/beta required')
            require(left.dtype == right.dtype == result.dtype == dtype and (bias is None or bias.dtype == dtype),
                    'Observed GEMM precision differs from declared profile: ' + name)
            with torch.no_grad(), torch.autocast(left.device.type, enabled=False):
                require(torch.equal(left, supplied.detach().to(dtype).reshape(-1, module.in_features))
                    and torch.equal(right, module.weight.detach().to(dtype).t()), 'Actual linear operands changed: ' + name)
                expected_bias = None if module.bias is None else module.bias.detach().to(dtype)
                require((bias is None) == (expected_bias is None) and (bias is None or torch.equal(bias, expected_bias)),
                        'Actual linear bias changed: ' + name)
                self.rows[name] = dict(operator=str(func), input_dtype=str(left.dtype), weight_dtype=str(right.dtype),
                    bias_dtype=None if bias is None else str(bias.dtype), output_dtype=str(result.dtype),
                    shape=list(result.shape), contraction_length=module.in_features, actual_operands_authenticated=True,
                    input_sha256=tensor_hash(left), weight_sha256=tensor_hash(right))
        elif str(func) == 'aten.gelu.default':
            require(self.last is not None and self.last not in self.gelus, 'Unique preceding linear for exact GELU required')
            approximate = kwargs.get('approximate', args[1] if len(args) > 1 else 'none')
            require(approximate == 'none' and args[0].dtype == result.dtype == self.wanted(self.last),
                    'Actual following GELU precision/approximation differs from profile')
            self.gelus[self.last] = dict(input_dtype=str(args[0].dtype), output_dtype=str(result.dtype), approximate=approximate)
        return result

    def validate(self):
        require(set(self.rows) == set(self.modules) and len(self.rows) == 77, 'All 77 original linear GEMMs required')
        require(set(self.gelus) == {'embed1', 'classifier1'} | {f'blocks.{i}.up' for i in range(12)},
                'All fourteen exact GELUs required')


def execute(model, inputs, profile, *, amp=True, audit=True):
    observer = LinearAudit(model, profile, amp)
    if not audit:
        require(profile == 'current_amp', 'Unobserved repeat is the original native execution only')
        with torch.enable_grad(), torch.autocast(inputs[0].device.type, dtype=torch.float16, enabled=amp):
            return model.forward_core(*inputs).detach().cpu()
    with precision_scope(model, profile), observer.attached(), torch.enable_grad(), \
            torch.autocast(inputs[0].device.type, dtype=torch.float16, enabled=amp):
        raw = model.forward_core(*inputs)
        with torch.autocast(inputs[0].device.type, enabled=False):
            loss = F.cross_entropy(raw.float(), torch.tensor([0, 9], device=raw.device))
        logits = raw.detach().cpu(); loss = loss.detach().cpu()
    observer.validate()
    expected = torch.float32 if not amp or 'classifier2' in P.PROFILES[profile] else torch.float16
    require(logits.dtype == expected and logits.shape == (2, 10) and bool(logits.isfinite().all()),
            'Finite raw output at the declared profile dtype required')
    return dict(logits=logits, ce_loss=loss, linear_gemms=observer.rows, exact_gelus=observer.gelus)


def hardware(device):
    device = torch.device(device)
    require(device.type in ('cpu', 'cuda'), 'CPU emulation or allocated GH200 only')
    if device.type == 'cuda':
        require(torch.cuda.is_available(), 'Allocate one GH200 for actual diagnosis')
        device = torch.device('cuda', 0) if device.index is None else device
        torch.cuda.set_device(device)
        require(torch.cuda.device_count() == 1 and 'GH200' in torch.cuda.get_device_name(device)
            and torch.cuda.get_device_capability(device) == (9, 0), 'Exactly one visible GH200 with capability 9.0 required')
        require(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is True,
                'Original FP16 reduced-precision reduction setting must remain True')
    return device


def run(source=ROOT, *, device='cpu', cases=P.CASES, expected_manifest_sha256=None, progress=None, case_sink=None,
        replay_inputs=None):
    started = time.monotonic(); cases = tuple(cases)
    if replay_inputs is None:
        require(cases and len(set(cases)) == len(cases) and all(c in P.CASES for c in cases), 'Distinct cases from the fixed population required')
        population=P.CASES;declaration=P.DECLARATION
    else:
        require(cases and tuple(replay_inputs)==cases and len(set(cases))==len(cases), 'Complete ordered saved-input population required')
        population=cases;declaration=dict(P.DECLARATION,cases=[dict(n=n,seed=s) for n,s in cases])
        for n,seed in cases:
            x,p,m=replay_inputs[(n,seed)]
            require(x.shape==(2,n,19) and p.shape==(2,n,4) and m.shape==(2,n)
                and x.dtype==p.dtype==torch.float32 and m.dtype==torch.bool
                and x.device.type==p.device.type==m.device.type=='cpu'
                and bool(x.isfinite().all()) and bool(p.isfinite().all()) and bool(m.any(-1).all()),
                'Finite original CPU input arrays required for replay')
    device = hardware(device)
    (models, fixtures, oracle, config, _observations), hashes, manifest = D.source_modules(
        source, expected_manifest_sha256=expected_manifest_sha256)
    report = dict(schema=P.SCHEMA, declaration=declaration, diagnostic_only=True, authorizes_training=False,
        optimizer_updates=0, backward_calls=0, root_data_opened=False, profile_selection='none',
        execution='actual_GH200' if device.type == 'cuda' else 'cpu_fp16_emulation_not_GPU_evidence',
        source=str(Path(source).resolve()), source_sha256=hashes, source_manifest_sha256=manifest,
        diagnostic_sha256=D.sha(__file__), support_sha256=D.sha(D.__file__), policy_sha256=D.sha(P.__file__),
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda, python=sys.version,
        numpy_version=np.__version__, weaver_version=importlib.metadata.version('weaver-core'),
        cudnn_version=torch.backends.cudnn.version(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        gpu_capability=list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None,
        gpu_total_memory=torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None,
        declared_production_precision=config.SCIENCE['precision'], parity=dict(config.PARITY), model_seed=101,
        source_schema=config.SCHEMA, source_forward_policy=getattr(config, 'AMP_FORWARD_POLICY', None),
        ce_execution='actual_execution_device_FP32_profile_CE_FP64_oracle_CE', ce_targets=[0, 9],
        requested_cases=[list(c) for c in cases], full_predeclared_population_checked=cases == population,
        input_origin='original_fixtures' if replay_inputs is None else 'authenticated_saved_qualification_arrays',
        native_backend_settings=dict(allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
            allow_fp16_accumulation=getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None)), cases=[])
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    reduction = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    accumulation = getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
        report['configured_reference_backends'] = dict(matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark)
        model = models.build_model(seed=101, trim=False, checkpointed=False).to(device).eval()
        require(sum(p.numel() for p in model.parameters()) == 2458763 and len(list(model.parameters())) == 227
            and len(model.blocks) == 12 and {p.dtype for p in model.parameters()} == {torch.float32}, 'Full original FP32-master topology required')
        initial = D.parameter_digest(model); report['initial_parameter_sha256'] = initial
        original_methods = {n: m.__dict__.get('forward') for n, m in model.named_modules()}
        for n, seed in cases:
            row = dict(n=n, seed=seed, errors={}, profiles={}); report['cases'].append(row)
            original_inputs=fixtures.core(2,n,dtype=torch.float32,seed=seed) if replay_inputs is None else replay_inputs[(n,seed)]
            inputs = tuple((v if replay_inputs is None else v.clone()).to(device) for v in original_inputs)
            identity = input_hashes(inputs); row['input_sha256'] = identity
            try:
                ref = execute(model, inputs, 'current_amp', amp=False)
                fp32 = ref.pop('logits'); fp32_loss = ref.pop('ce_loss')
                row.update(fp32_logits=fp32.tolist(), fp32_ce_loss=float(fp32_loss), fp32_precision=ref)
                exact = None
                if n in P.ORACLE_LENGTHS:
                    with torch.no_grad(), torch.autocast(device.type, enabled=False):
                        parameters = {k: v.detach().double() for k, v in model.named_parameters()}
                        exact_device = oracle.model(inputs[0].double(), inputs[1].double(), inputs[2], parameters)
                        exact_loss = F.cross_entropy(exact_device, torch.tensor([0, 9], device=device)).cpu()
                        exact = exact_device.cpu()
                    row.update(independent_fp64_logits=exact.tolist(), independent_fp64_ce_loss=float(exact_loss),
                        fp32_to_independent_fp64=D.comparison(fp32, exact, 2e-5, 2e-6),
                        fp32_ce_to_independent_fp64=D.comparison(fp32_loss, exact_loss, 2e-5, 2e-6))
                    del parameters, exact_device
                for profile in P.PROFILES:
                    if progress: progress(dict(n=n, seed=seed, profile=profile, status='collecting'))
                    try:
                        result = execute(model, inputs, profile); logits = result.pop('logits'); loss = result.pop('ce_loss')
                        entry = dict(counterfactual_precision_exception=profile != 'current_amp',
                            fp32_linear_modules=list(P.PROFILES[profile]), raw_logits=logits.tolist(),
                            output_dtype=str(logits.dtype), ce_loss=float(loss), precision=result,
                            to_fp32=per_jet(logits, fp32), ce_to_fp32=D.comparison(loss, fp32_loss, .002, .002))
                        if exact is not None:
                            entry.update(to_independent_fp64=per_jet(logits, exact),
                                ce_to_independent_fp64=D.comparison(loss, exact_loss, .002, .002))
                        row['profiles'][profile] = entry
                    except Exception as error:
                        row['errors'][profile] = type(error).__name__ + ': ' + str(error)
                    finally:
                        require(D.parameter_digest(model) == initial and all(p.grad is None for p in model.parameters()),
                                'Diagnostic changed model state or populated gradients')
                        require(all(m.__dict__.get('forward') is original_methods[name] for name, m in model.named_modules()),
                                'Temporary precision methods were not restored')
                        require(all(not m.training for m in model.modules()) and input_hashes(inputs) == identity,
                                'Diagnostic changed modes or original inputs')
                        require(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction == reduction
                            and getattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation', None) == accumulation,
                            'Diagnostic changed the native FP16 reduction/accumulation settings')
                        require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
                            and not torch.backends.cudnn.benchmark, 'Configured reference backends changed')
                repeated = execute(model, inputs, 'current_amp', audit=False)
                native = row['profiles'].get('current_amp')
                if native is not None:
                    original = torch.tensor(native['raw_logits'], dtype=torch.float16)
                    row['native_after_restoration_repeat_exact'] = bool(torch.equal(original, repeated))
                    row['native_repeat_maximum_error'] = float((original.double()-repeated.double()).abs().max())
            except Exception as error:
                row['errors']['references_or_repeat'] = type(error).__name__ + ': ' + str(error)
            row.update(parameters_and_buffers_unchanged=D.parameter_digest(model) == initial,
                parameter_gradients_unpopulated=all(p.grad is None for p in model.parameters()),
                original_inputs_unchanged=input_hashes(inputs) == identity)
            if case_sink: case_sink(row)
            del inputs
        require(D.frozen_manifest(Path(source)) == manifest and all(D.sha(Path(source)/n) == h for n, h in hashes.items()),
                'Original source changed during diagnostic')
        report['diagnostic_complete'] = all(not c['errors'] and list(c['profiles']) == list(P.PROFILES) for c in report['cases'])
        report['native_repeats_exact'] = all(c.get('native_after_restoration_repeat_exact') is True for c in report['cases'])
        report['comparisons_are_descriptive_not_admission'] = True
        report['seconds'] = time.monotonic()-started
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = previous
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = reduction
        if accumulation is not None: torch.backends.cuda.matmul.allow_fp16_accumulation = accumulation


def write_new_json(path, value):
    path = Path(path); encoded = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists(): raise FileExistsError('Never overwrite diagnostic evidence')
    fd, temporary = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(encoded); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def brief(report):
    profiles = {}
    for profile in P.PROFILES:
        entries = [(c, c['profiles'][profile]) for c in report['cases'] if profile in c['profiles']]
        failures = [dict(n=c['n'], seed=c['seed'], jet_index=i, ratio=v['maximum_tolerance_ratio'])
            for c, e in entries for i, v in enumerate(e['to_fp32']['per_jet']) if not v['criterion_met']]
        profiles[profile] = dict(cases=len(entries), jets=2*len(entries), fp32_forward_failures=failures,
            worst_fp32_ratio=max((e['to_fp32']['maximum_tolerance_ratio'] for _, e in entries), default=None),
            fp64_reference_jets=sum(len(e.get('to_independent_fp64', {}).get('per_jet', [])) for _, e in entries),
            fp64_forward_failed_jets=sum(not v['criterion_met'] for _, e in entries
                for v in e.get('to_independent_fp64', {}).get('per_jet', [])),
            failed_ce_comparisons=sum(e[k]['passed'] is not True for _, e in entries
                for k in ('ce_to_fp32', 'ce_to_independent_fp64') if k in e))
    return dict(execution=report['execution'], diagnostic_complete=report['diagnostic_complete'],
        full_predeclared_population_checked=report['full_predeclared_population_checked'],
        native_repeats_exact=report['native_repeats_exact'], authorizes_training=False, profile_selection='none',
        strict_fp32_reference_failed_cases=[dict(n=c['n'], seed=c['seed']) for c in report['cases']
            if 'fp32_to_independent_fp64' in c and (not c['fp32_to_independent_fp64']['passed']
                or not c['fp32_ce_to_independent_fp64']['passed'])],
        collection_errors=[dict(n=c['n'], seed=c['seed'], errors=c['errors']) for c in report['cases'] if c['errors']],
        profiles=profiles)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--expected-manifest-sha256')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv); output = D.safe_output(args.output, args.source)
    if args.threads < 1: parser.error('Positive thread count required')
    if output.name != 'report.json': parser.error('Use report.json inside a fresh diagnostic directory')
    if (output.parent/'summary.json').exists(): raise FileExistsError('Never overwrite diagnostic summary')
    output.parent.mkdir(parents=True, exist_ok=True); case_directory = output.parent/'cases'; case_directory.mkdir(exist_ok=False)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        report = run(args.source, device=args.device, expected_manifest_sha256=args.expected_manifest_sha256,
            progress=lambda row: print(json.dumps(row), flush=True),
            case_sink=lambda row: write_new_json(case_directory/f"n{row['n']}_s{row['seed']}.json", row))
    finally:
        torch.set_num_threads(previous_threads)
    write_new_json(output, report)
    summary = dict(brief(report), output=str(output), report_sha256=D.sha(output),
        source_manifest_sha256=report['source_manifest_sha256'], initial_parameter_sha256=report['initial_parameter_sha256'])
    write_new_json(output.parent/'summary.json', summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return 0 if report['diagnostic_complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
