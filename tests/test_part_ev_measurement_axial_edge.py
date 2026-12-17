"""Local FP16 regression diagnostics. These never produce GH200 admission evidence."""
import pytest
import torch

from part_ev_measurement_axial import fixtures, packets as Q, verification as V
from part_ev_measurement_axial.config import AMP_GRADIENT_POLICY, SCIENCE
from part_ev_measurement_axial.model import build_model
from part_ev_measurement_axial.pairs import PairEncoder


CPU = torch.device('cpu')


@pytest.fixture(scope='module', autouse=True)
def limited_threads():
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        yield
    finally:
        torch.set_num_threads(before)


def run_role(raw, geo, role):
    model = build_model(trim=False, checkpointed=False).eval()
    dtype = torch.float64 if role == 'fp64' else torch.float32
    if role == 'fp64':
        model.double()
    values = V.values(raw, CPU, dtype)
    for x in values[:3]:
        x.requires_grad_()
    seen = set()

    def observe_edge(module, args, result):
        assert module.bias is None and args[0].dtype == torch.float32
        assert result.dtype == torch.float16
        assert args[0].norm(dim=-1).max() <= 1.00001
        seen.add(module)

    if role == 'fp16':
        for stage in model.stages:
            stage.particle.edge.register_forward_hook(observe_edge)
    with torch.autocast('cpu', dtype=torch.float16, enabled=role == 'fp16'):
        logits = model.forward_core(*values, fixed_geometry=geo)
        objective = (logits * torch.arange(1, 11, dtype=logits.dtype) / 10).sum()
    objective.backward()  # The frozen numerical probe uses loss scale one.
    if role == 'fp16':
        assert len(seen) == 8
    return V.gradients(model), [x.grad.detach() for x in values[:3]]


@pytest.mark.parametrize('n,seed', AMP_GRADIENT_POLICY['gradient_cases'])
def test_fp16_edge_execution_all_frozen_gradient_units(n, seed):
    assert SCIENCE['edge_projection'] == dict(execution='bias_free_factored_v2', factor=8)
    raw = fixtures.batch(2, n, seed=seed)
    v = V.values(raw, CPU)
    geo = PairEncoder.geometry(v[2], v[3][:, 0])
    half, half_inputs = run_role(raw, geo, 'fp16')
    for role in ('fp32', 'fp64'):
        reference, inputs = run_role(raw, geo, role)
        context = f'n={n} seed={seed} fp16 vs {role}'
        results = Q.compare_gradients(half, reference, amp=True, context=context)
        assert len(results) == 849
        worst = max(results, key=lambda k: results[k]['maximum_tolerance_ratio'])
        print(context, worst, results[worst]['maximum_tolerance_ratio'])
        for actual, expected in zip(half_inputs, inputs):
            Q.close(actual.double(), expected.double(), rtol=.01, atol=.001, norm=True)
        if n == 128:
            key = 'stages.3.particle.edge.weight'
            print(key, context, results[key])
            # Inject an error in this unit alone. Even one bad tensor must fail.
            bad = dict(half)
            bad[key] = half[key].clone()
            bad[key][0, 0] += 1.
            with pytest.raises(ValueError) as failure:
                Q.compare_gradients(bad, reference, amp=True, context=context)
            assert all(s in str(failure.value) for s in
                       (key, context, 'l2_error=', 'limit=', 'reference_l2=', 'max_abs_error='))


def test_local_fp16_forward_bank_and_no_cpu_admission():
    rows, shared = V.forward_bank(CPU, amp=True)
    assert shared is None and len(rows) == 16
    with pytest.raises(ValueError, match='actual CUDA'):
        V.active(CPU, amp=True)
