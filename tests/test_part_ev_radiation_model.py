"""Actual native model, active gradients and graph/state ownership."""
from copy import deepcopy
import pytest
import torch
from part_ev_radiation import verification as V,runtime as R,restart as S,benchmark as B
from part_ev_radiation.model import build_model,head_key
from part_ev_radiation.head import RadiationHead
from part_ev_radiation.precision import audit_precision,EXPECTED_SENSITIVE

torch.set_num_threads(1)


def test_native_identity_rng_inventory_and_observed_precision():
    assert V.identity(torch.device('cpu'))['passed']
    model=build_model(trim=False)
    assert sum(p.numel() for p in model.parameters())==2420976
    assert sum(p.numel() for n,p in model.named_parameters() if head_key(n))==93514
    assert len([p for n,p in model.named_parameters() if head_key(n)])==16
    values,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with audit_precision(model,expected_dtype=torch.float32) as observed:model(*values)
    assert observed['sensitive']==EXPECTED_SENSITIVE


def test_active_full_model_uses_independent_scalar_finite_program():
    row=V.active_parity(torch.device('cpu'),particles=5)
    assert row['passed'] and len(row['active_parameters'])==16 and len(row['native_state_parameters'])==32


def test_checkpoint_lifetimes_boundaries_native_calls_permutations_and_exception_cleanup():
    assert V.boundaries(torch.device('cpu'))['passed']


@pytest.mark.parametrize('kind',['coincident','one','two','undefined_jet'])
def test_whole_adapter_including_bias_and_native_context_is_zero_when_unsupported(kind):
    head=RadiationHead();h=torch.randn(1,7,128);z=torch.randn(1,128)
    values=V.fixture(7,'coincident' if kind=='coincident' else 'ordinary',torch.device('cpu'))
    if kind in ('one','two'):values[3][...,1 if kind=='one' else 2:]=False
    if kind=='undefined_jet':
        values[2][:,0]=0;values[2][:,1]=0;values[2][:,2]=1;values[2][:,3]=2
    with torch.no_grad():head.output.weight.normal_();head.output.bias.fill_(4.)
    out,_=head.forward_details(h,z,values[2],values[3][:,0])
    assert not out.any()


def test_ordinary_forward_health_is_measured_and_invalid_forward_cannot_reach_optimizer():
    assert V.failures(torch.device('cpu'))['passed']
    m,opt,scaler=R.fresh('radiation',torch.device('cpu'),trim=False)
    v,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'));row=R.step(m,opt,scaler,v,y,0)
    assert row['physics']['events']==2 and row['physics']['direction_failures']==0
    assert row['physics']['supported_pairs']>0


def test_actual_learning_populates_ranger_and_exact_and_bounded_disk_continuation(tmp_path):
    model,opt,scaler,learning=V.learning(torch.device('cpu'))
    assert learning['successful_updates']==16
    row=S.probe(model,opt,scaler,torch.device('cpu'),tmp_path/'restart')
    assert row['passed'] and all(r['exact_restore'] for r in row['trials'])


def test_full_batch_particle_capacity_of_active_branch_on_cpu_not_a_full_gpu_model_claim():
    from part_ev_radiation.observations import physical_health
    head=RadiationHead(checkpointed=True)
    with torch.no_grad():head.output.weight.normal_(std=.02)
    values,_=R.tensors(R.fixed_batch(512,128),torch.device('cpu'))
    h=torch.randn(512,128,128,requires_grad=True);z=torch.randn(512,128,requires_grad=True)
    with physical_health() as health:
        correction,_=head.forward_details(h,z,values[2],values[3][:,0])
        correction.square().mean().backward()
    assert correction.shape==(512,10) and correction.isfinite().all()
    assert health['events']==512 and health['direction_failures']==0 and health['supported_pairs']>0
    assert h.grad.isfinite().all() and h.grad.abs().max()>0
    assert z.grad.isfinite().all() and z.grad.abs().max()>0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires an allocated GPU; no CPU AMP claim')
def test_allocated_cuda_amp_active_precision():
    assert V.active_parity(torch.device('cuda'),amp=True)['passed']
