"""Real full backbone, active gradients, checkpoint graph ownership and restart."""
from copy import deepcopy
import pytest
import torch
from part_ev_covariance import verification as V,runtime as R,restart as S
from part_ev_covariance.model import build_model,head_key
from part_ev_covariance.head import CovarianceHead
from part_ev_covariance.precision import audit_precision,EXPECTED_SENSITIVE
from part_ev_covariance.observations import core_health

torch.set_num_threads(1)
CPU=torch.device('cpu')


def test_native_identity_initialization_counts_buffers_and_real_precision():
    assert V.identity(CPU)['passed']
    m=build_model(trim=False);head=m.mod.covariance
    assert sum(p.numel() for p in m.parameters())==2450769
    assert sum(p.numel() for n,p in m.named_parameters() if head_key(n))==123307
    assert len([n for n,p in m.named_parameters() if head_key(n)])==20
    assert not head.scorer.weight.any() and not head.scorer.bias.any() and not head.output.weight.any()
    v,_=R.tensors(R.fixed_batch(2,7),CPU)
    with audit_precision(m,expected_dtype=torch.float32) as trace:m(*v)
    assert trace['sensitive']==EXPECTED_SENSITIVE


def test_active_whole_model_independent_unsegmented_gradients_reach_state_and_bias_heads():
    row=V.active_parity(CPU,particles=5)
    assert row['passed'] and len(row['active_parameters'])==20 and len(row['native_state_parameters'])==32
    assert len(row['native_bias_parameters'])==32


def test_native_counts_particle_boundaries_two_forwards_modes_permutations_and_exception_cleanup():
    assert V.boundaries(CPU)['passed']


@pytest.mark.parametrize('kind',['constant','singleton'])
def test_whole_head_bias_and_native_context_are_gated_for_zero_covariance(kind):
    head=CovarianceHead();n=1 if kind=='singleton' else 17
    x=torch.full((2,n,32),.25,dtype=torch.float64,requires_grad=True)
    score=torch.randn(2,n,dtype=torch.float64,requires_grad=True);valid=torch.ones(2,n,dtype=torch.bool)
    with torch.no_grad():head.output.weight.normal_();head.output.bias.fill_(5.)
    out,_=head.from_projected(x,score,torch.randn(2,128),valid)
    assert not out.any()
    gradients=torch.autograd.grad(out.sum(),(x,score))
    assert all(g.isfinite().all() and not g.any() for g in gradients)


def test_mask_before_neural_view_handles_arbitrary_padded_queries_and_zero_gradients():
    head=CovarianceHead();h=torch.randn(2,17,128,requires_grad=True);valid=torch.ones(2,17,dtype=torch.bool);valid[:,5:]=False
    with torch.no_grad():h[:,5:]=float('nan');head.output.weight.normal_(std=.02)
    out,_=head.forward_details(h,torch.randn(2,128),valid);out.square().sum().backward()
    assert out.isfinite().all() and h.grad.isfinite().all() and not h.grad[:,5:].any()


def test_direct_projected_interface_never_autocasts_neural_or_matrix_path():
    head=CovarianceHead();x,s,valid=V.view_fixture(7,'ordinary',CPU)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        out,data=head.from_projected(x,s,torch.randn(1,128),valid)
    assert out.dtype==torch.float32 and data['root'].dtype==torch.float64


@pytest.mark.parametrize('constant',['identity','upper_indices','svec_scale'])
def test_fixed_numerical_buffers_cannot_change_during_state_reload(constant):
    head=CovarianceHead();state=deepcopy(head.state_dict());state[constant].flatten()[0]+=1
    with pytest.raises(RuntimeError,match='Fixed covariance numerical constant changed'):head.load_state_dict(state)


def test_pure_segmented_checkpoints_match_eager_across_two_outstanding_forwards():
    a=CovarianceHead(checkpointed=True);b=CovarianceHead(checkpointed=False)
    with torch.no_grad():a.output.weight.normal_(std=.03);a.scorer.weight.normal_(std=.1)
    b.load_state_dict(a.state_dict());results=[]
    h=torch.randn(2,17,128);context=torch.randn(2,128);mask=torch.ones(2,17,dtype=torch.bool)
    for head in (a,b):
        x=h.detach().clone().requires_grad_();z=context.detach().clone().requires_grad_()
        out,_=head.forward_details(x,z,mask);second,_=head.forward_details(x*.7,z*.8,mask)
        (out.square().sum()+second.square().sum()).backward()
        results.append((out.detach(),x.grad,z.grad,{n:p.grad for n,p in head.named_parameters()}))
    for l,r in zip(results[0][:3],results[1][:3]):torch.testing.assert_close(l,r,atol=2e-5,rtol=2e-4)
    for n,l in results[0][3].items():torch.testing.assert_close(l,results[1][3][n],atol=2e-4,rtol=1e-3)


def test_failure_paths_and_real_sixteen_update_populated_ranger_disk_continuation(tmp_path):
    assert V.failures(CPU)['passed']
    m,opt,scaler,learning=V.learning(CPU)
    assert learning['successful_updates']==16 and len(learning['parameters'])==20
    probe=S.probe(m,opt,scaler,CPU,tmp_path/'restart')
    assert probe['passed'] and all(r['exact_restore'] for r in probe['trials'])


def test_active_full_capacity_branch_forward_backward_on_cpu_not_gpu_memory_claim():
    head=CovarianceHead(checkpointed=True)
    with torch.no_grad():head.output.weight.normal_(std=.02);head.scorer.weight.normal_(std=.1)
    h=torch.randn(512,128,128,requires_grad=True);context=torch.randn(512,128,requires_grad=True)
    with core_health() as health:
        out,_=head.forward_details(h,context,torch.ones(512,128,dtype=torch.bool));out.square().mean().backward()
    assert out.shape==(512,10) and health['events']==512 and health['active']==512 and health['offdiagonal']==512
    assert h.grad.isfinite().all() and context.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires allocated GPU; no CPU AMP claim')
def test_allocated_cuda_native_amp_with_fp64_core():
    assert V.active_parity(torch.device('cuda'),amp=True)['passed']
