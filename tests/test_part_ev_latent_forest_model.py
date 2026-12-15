"""Integrated native preservation, active routes, checkpoint execution and learning."""
from copy import deepcopy
import os
import pytest
import torch
from part_ev_latent_forest import verification as V,runtime as R
from part_ev_latent_forest.model import build_model,head_key
from part_ev_latent_forest.head import LatentForestHead,core
from part_ev_latent_forest.math_verification import math_checks
from part_ev_latent_forest.evidence import validate_math
from part_ev_latent_forest import fixtures

torch.set_num_threads(2)

def test_exact_specified_inventory_initialization_and_native_rng():
    native=build_model('control',trim=False);rng=torch.get_rng_state()
    forest=build_model(trim=False)
    assert torch.equal(torch.get_rng_state(),rng)
    common={k:v for k,v in forest.state_dict().items() if not head_key(k)}
    assert list(common)==list(native.state_dict())
    assert all(torch.equal(v,native.state_dict()[k]) for k,v in common.items())
    assert sum(p.numel() for p in forest.parameters())==2383690
    head=forest.mod.latent_forest
    assert len(list(head.parameters()))==23 and sum(p.numel() for p in head.parameters())==56228
    assert head.output.weight.count_nonzero()==head.root_score.weight.count_nonzero()==head.alpha_score.weight.count_nonzero()==0
    assert float(2**(-3+11*head.alpha_score.bias.detach().sigmoid()))==pytest.approx(32.)
    assert float((4*head.theta.detach().sigmoid()).max())==pytest.approx(1.)
    assert {n for n,_ in head.named_buffers()}=={'identity','diagonal','joint_indices','joint_weights'}
    assert head.joint_weights.dtype==torch.float64

def test_native_zero_head_identity_including_gradients_rng_and_buffers():
    assert V.identity(torch.device('cpu'))['passed']

def test_active_independent_head_full_model_gradients():
    result=V.active(torch.device('cpu'));assert result['gradient_tensors']==308
    assert len([n for n in result['active_parameters'] if n.startswith('mod.latent_forest.')])==23
    assert len([n for n in result['active_parameters'] if '.state.' in n])==32

def test_checkpoint_eager_two_outstanding_graphs_native_calls_and_exception_cleanup():
    row=V.execution(torch.device('cpu'))
    assert row['passed'] and row['diagnostics_not_double_counted'] and len(row['native_calls'])==22

def test_actual_fresh_ranger_learning_updates_all_routes_and_repeats():
    _,_,_,result=V.learning(torch.device('cpu'))
    assert result['successful_updates']==16 and result['final_loss_mean']<result['initial_loss_mean']
    assert result['fresh_repeat']['passed']

def test_real_cpu_gradscaler_overflow_preserves_optimizer_and_success_clock():
    row=V.overflow(torch.device('cpu'));assert row['optimizer_exact'] and row['attempt_advanced']

def test_all_invalid_forests_rejected_before_backward_ranger():
    result=V.failures(torch.device('cpu'));assert result['rejected_cases']==16 and result['before_backward']

def test_exhaustive_math_and_full_head_vjps_are_authentically_reconstructed():
    proof=math_checks(small=True);validate_math(proof,small=True)
    changed=deepcopy(proof);changed['enumeration'][2]['actual_statistics']['entropy']+=.1
    with pytest.raises(ValueError):validate_math(changed,small=True)
    missing=deepcopy(proof);missing['head']['gradients'].pop('root_score.weight')
    with pytest.raises(ValueError):validate_math(missing,small=True)

def test_recomputation_rechecks_health_without_forward_observation_mutation(monkeypatch):
    import part_ev_latent_forest.head as module
    head=LatentForestHead(checkpointed=True);head.output.weight.data.fill_(.02)
    args=fixtures.core(particles=3,dtype=torch.float32);args[0].requires_grad_()
    output=head(*args)[0]
    def broken(*a,**kw):raise FloatingPointError('injected recomputation mathematics failure')
    monkeypatch.setattr(module,'infer',broken)
    with pytest.raises(FloatingPointError,match='recomputation'):output.square().sum().backward()

def test_singleton_correction_exact_zero_even_with_nonzero_output():
    head=LatentForestHead();head.output.weight.data.normal_()
    result=head(*fixtures.core(particles=1,dtype=torch.float32))[0]
    assert torch.equal(result,torch.zeros_like(result))

@pytest.mark.skipif(not torch.cuda.is_available() or 'GH200' not in torch.cuda.get_device_name(0),reason='Requires actual GH200 AMP/recomputation; S3 remains pending')
def test_actual_gh200_amp_identity_active_learning_overflow_and_precision():
    if not os.environ.get('SLURM_JOB_ID'):pytest.skip('Requires a later authorized GH200 allocation')
    device=torch.device('cuda',0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert V.identity(device,amp=True)['passed'];assert V.active(device,amp=True)['passed']
    assert V.execution(device)['passed'];assert V.overflow(device)['passed']
    assert V.learning(device)[3]['fresh_repeat']['passed']
