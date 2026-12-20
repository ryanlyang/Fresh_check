"""Regression for Tigris 1433711 and the missing CUDA worker phase labels."""
from contextvars import Context
from copy import deepcopy

import pytest
import torch

from part_ev_measurement_axial import benchmark, engine, evidence, precision, runtime as R


CPU = torch.device('cpu')


@pytest.fixture(scope='module', autouse=True)
def bounded_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def prepared_spec(model, arm):
    names = sorted(n for n, m in model.named_modules()
                   if isinstance(m, (torch.nn.Linear, torch.nn.Conv1d)))
    return {'linear_inventories': {arm: names}}


@pytest.mark.parametrize('arm,count', [('control', 69), ('candidate', 196)])
def test_timed_arm_and_validation_observe_the_entire_prepared_inventory(arm, count):
    model, opt, scaler = R.fresh(arm, CPU)
    spec = prepared_spec(model, arm)
    batch = R.fixed_batch(512, 3)
    timed = benchmark.timed_training(model, opt, scaler, iter([batch, batch]), CPU,
                                     warmup=1, steps=1, windows=[1])
    assert [len(w['body']) for w in timed['shape_witnesses']] == [8, 8]
    validation = engine.validate(model, iter([batch]), CPU, 512, audit=True)
    assert validation['events'] == 512
    expected = {f'cls_blocks.{i}.attn.out_proj' for i in range(2)}
    if arm == 'control':
        expected = {'mod.' + name for name in expected}
        expected.update(f'mod.blocks.{i}.attn.attention.reference.out_proj' for i in range(8))
    for record in (timed, validation):
        row = record['precision']
        seen = row['observed_activations']
        assert len(seen) == count
        assert {n for n in seen if n.endswith('.out_proj')} == expected
        evidence.precision(row, 'torch.float32', arm, spec, backward=record is timed)
        for name in expected:
            broken = deepcopy(row)
            del broken['observed_activations'][name]
            with pytest.raises(ValueError, match='missing=') as error:
                evidence.precision(broken, 'torch.float32', arm, spec)
            assert name in str(error.value)
        broken = deepcopy(row)
        broken['observed_activations']['unrelated.out_proj'] = 'torch.float32'
        with pytest.raises(ValueError, match='unexpected='):
            evidence.precision(broken, 'torch.float32', arm, spec)


@pytest.mark.parametrize('arm', ['candidate', 'control'])
def test_real_backward_in_fresh_python_context_during_half_autocast(arm):
    # Reproduce the missing caller ContextVar independently of accelerator availability.
    model, _, _ = R.fresh(arm, CPU)
    spec = prepared_spec(model, arm)
    values, labels = R.tensors(R.fixed_batch(3, 7), CPU)
    with precision.audit_precision(model, expected_dtype=torch.float16) as row:
        with torch.autocast('cpu', dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(*values).float(), labels)
        assert all(key.startswith('forward:') for key in row['functional'])
        with precision.backward_phase():
            fresh = Context()
            assert fresh.run(precision.PHASE.get) == 'forward'
            fresh.run(loss.backward)
    evidence.precision(row, 'torch.float16', arm, spec, backward=True)
    assert all(p.grad is not None for p in model.parameters())
    assert precision.observed_phase() == 'forward'
    ops = row['functional']
    assert any(k.startswith('backward:') for k in ops)
    broken = dict(row, functional={k:v for k,v in ops.items() if k.startswith('forward:')})
    with pytest.raises(ValueError, match='Backward/recompute'):
        evidence.precision(broken, 'torch.float16', arm, spec, backward=True)
    if arm == 'candidate':
        qk = {k for k in ops if k.startswith('backward:axial.qk:')}
        assert qk and all(ops[k] > 0 for k in qk)
        broken = dict(row, functional={k:v for k,v in ops.items() if k not in qk})
        with pytest.raises(ValueError, match='checkpoint recomputation'):
            evidence.precision(broken, 'torch.float16', arm, spec, backward=True)
        broken = dict(row, functional={k:0 if k in qk else v for k,v in ops.items()})
        with pytest.raises(ValueError, match='operation count'):
            evidence.precision(broken, 'torch.float16', arm, spec, backward=True)


def test_native_projection_witness_uses_returned_activation_and_cleans_up_on_error():
    model, _, _ = R.fresh('control', CPU)
    native = model.mod.blocks[0].attn.attention.reference
    values, _ = R.tensors(R.fixed_batch(3, 7), CPU)
    before = {n:len(m._forward_hooks) for n,m in model.named_modules()}

    def bad_projection(module, inputs, output):
        return output[0].double(), output[1]

    handle = native.register_forward_hook(bad_projection)
    try:
        with pytest.raises(ValueError, match=r'reference\.out_proj.*torch.float64'):
            with precision.audit_precision(model):
                model(*values)
    finally:
        handle.remove()
    assert before == {n:len(m._forward_hooks) for n,m in model.named_modules()}


def test_benchmark_rejects_forward_only_trace_before_expensive_probes(tmp_path, monkeypatch):
    from unittest.mock import Mock
    model, _, _ = R.fresh('candidate', CPU)
    spec = prepared_spec(model, 'candidate')
    spec.update(content_hash='campaign', source_sha256='source', science_sha256='science',
                data_contents_sha256='synthetic', environment={}, cpu_math={})
    values, _ = R.tensors(R.fixed_batch(3, 7), CPU)
    with precision.audit_precision(model, expected_dtype=torch.float16) as trace:
        with torch.autocast('cpu', dtype=torch.float16):
            model(*values)
    monkeypatch.setattr(R, 'DEADLINE', float('inf'))
    monkeypatch.setattr(benchmark.D, 'HostSampler', Mock())
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda device: None)
    monkeypatch.setattr(benchmark.V, 'active', lambda *a, **kw: dict(shared_state={}))
    monkeypatch.setattr(benchmark.V, 'execution', lambda *a, **kw: dict(precision=trace, packet={}))
    later = Mock(side_effect=AssertionError('Unexpected continuation after failed precision probe'))
    monkeypatch.setattr(benchmark.V, 'failures', later)
    with pytest.raises(ValueError, match='Backward/recompute precision unobserved'):
        benchmark.run(tmp_path, spec, dict(content_hash='launch'), CPU, dict(gpu={}))
    later.assert_not_called()
    saved = benchmark.P.checked(tmp_path / 'benchmark.json')
    assert saved['complete'] is False and saved['models'] == {}
    assert 'Backward/recompute precision unobserved' in saved['error']
