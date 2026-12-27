"""Observed AMP modules plus FP32 macro contractions and checkpoint recomputation."""
from contextlib import contextmanager
import threading
import torch
from torch import nn
from part_ev_reciprocal_refinement import precision as original
from part_ev_reciprocal_refinement_v2.precision import EnginePhase

LEARNED = ('projection', 'return', 'direction_analysis', 'direction_return')


def validate(row, dtype, inventory, *, recomputed):
    if (row.get('policy') != 'diagnostic_fp32_macros_amp_elsewhere_v1'
        or row.get('parameter_dtypes') != ['torch.float32']
        or row.get('expected_activation_dtype') != dtype
        or row.get('fp16_reduced_precision_reduction') is not True):
        raise ValueError('Diagnostic precision identity changed')
    needed = {n for n in inventory if not n.endswith('.out_proj')}
    seen = row['observed_activations']
    if not seen or set(seen) != needed or any(v != dtype for v in seen.values()):
        raise ValueError('Complete unchanged outside-core module precision required')
    ops = row['functional']
    if not ops or not any('.mm.' in k or '.bmm.' in k for k in ops):
        raise ValueError('Functional contractions unobserved')
    for phase in ('forward', 'backward') if recomputed else ('forward',):
        for scope in LEARNED:
            rows = {k: n for k, n in ops.items() if k.startswith(phase + ':refinement.' + scope + ':')
                    and any(op in k for op in ('aten.mm.', 'aten.addmm.', 'aten.bmm.'))}
            if sum(rows.values()) != 6 or any(k.rsplit(':', 1)[-1] != 'torch.float32' for k in rows):
                raise ValueError('All six FP32 macro contractions required: ' + phase + '/' + scope)
    for scope in ('statistics', 'update'):
        rows = [k for k in ops if k.startswith('forward:refinement.' + scope + ':')]
        if not rows or any(k.rsplit(':', 1)[-1] != 'torch.float32' for k in rows):
            raise ValueError('FP32 statistics/update scope missing or changed')
    if recomputed and row.get('backward_boundary_thread') is None:
        raise ValueError('Checkpoint backward boundary unobserved')


@contextmanager
def audit_precision(model, *, expected_dtype=torch.float32):
    if {p.dtype for p in model.parameters()} != {torch.float32}:
        raise ValueError('Original FP32 masters required')
    row = dict(policy='diagnostic_fp32_macros_amp_elsewhere_v1', parameter_dtypes=['torch.float32'],
               expected_activation_dtype=str(expected_dtype), observed_activations={}, functional={},
               fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
               phase_context_mismatches={}, backward_boundary_thread=None, passed=False)
    handles = []
    phase = {'name': 'forward'}

    def hook(name):
        def observe(_module, _inputs, output):
            row['observed_activations'][name] = str(output.dtype)
            if output.dtype != expected_dtype:
                raise ValueError('Outside-core AMP changed: ' + name)
        return observe

    def boundary(_module, _inputs, output):
        if output.requires_grad:
            def backward(_gradient):
                phase['name'] = 'backward'
                row['backward_boundary_thread'] = threading.get_ident()
            handles.append(output.register_hook(backward))

    try:
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                handles.append(module.register_forward_hook(hook(name)))
        handles.append(model.register_forward_hook(boundary))
        with original.Operations(row), EnginePhase(row, phase):
            yield row
        recomputed = bool(model.training and row['backward_boundary_thread'] is not None
                          and all(m.checkpointed for m in model.mod.macros))
        validate(row, str(expected_dtype), original.linear_inventory(model), recomputed=recomputed)
        if torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is not row['fp16_reduced_precision_reduction']:
            raise ValueError('Backend reduction flag changed')
        row['passed'] = True
    except Exception as error:
        error.precision_evidence = row
        raise
    finally:
        for handle in handles:
            handle.remove()
