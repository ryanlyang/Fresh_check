from copy import deepcopy
import pytest
import torch
from part_ev_origin_tracking import runtime as R,verification as V
from part_ev_origin_tracking.head import OriginHead
from part_ev_origin_tracking.model import build_model,head_key,deployment
from part_ev_origin_tracking.precision import audit_precision,EXPECTED_SENSITIVE

torch.set_num_threads(1)


def test_deployment_declares_model_assumptions_without_claiming_producer_certification():
    from part_ev_origin_tracking.audit import CONTRACT_SHA256
    row=deployment()
    assert row['schema']=='declared_origin_deployment_v2'
    assert row['measurement_contract_sha256']==CONTRACT_SHA256
    assert row['classifier_admission_required'] and row['historical_delphes_tag'] is None
    assert row['dataset_geometry_certified'] is False and 'geometry_admission_required' not in row


def test_native_zero_start_outputs_gradients_rng_and_complete_inventory():
    evidence=V.identity(torch.device('cpu'))
    assert evidence['passed'] and evidence['native_rng_exact']
    model=build_model(trim=False)
    assert sum(p.numel() for p in model.parameters())==2365872
    assert sum(p.numel() for n,p in model.named_parameters() if head_key(n))==38410
    assert len([p for n,p in model.named_parameters() if head_key(n)])==19
    xs,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with audit_precision(model,expected_dtype=torch.float32) as row:model(*xs)
    assert row['sensitive']==EXPECTED_SENSITIVE


def test_active_nonzero_head_and_eight_state_branches_against_finite_autograd_oracle():
    row=V.active_parity(torch.device('cpu'),particles=5)
    assert row['passed'] and len(row['active_parameters'])==19 and len(row['native_state_parameters'])==32


def test_boundaries_masks_permutation_two_graphs_exception_cache_cleanup():
    assert V.boundaries(torch.device('cpu'))['passed']


@pytest.mark.parametrize('kind',['neutral','two_tracks','no_errors'])
def test_entire_new_adapter_gate_zero_even_with_nonzero_output_bias(kind):
    values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    torch.manual_seed(1);head=OriginHead(checkpointed=False);h=torch.randn(2,7,128);context=torch.randn(2,128)
    with torch.no_grad():
        head.particle_out.weight.normal_();head.particle_out.bias.fill_(3)
        head.output.weight.normal_();head.output.bias.fill_(4)
    if kind=='neutral':values[1][:,5]=0
    if kind=='two_tracks':values[3][...,2:]=False
    if kind=='no_errors':values[1][:,12]=0;values[1][:,14]=1
    delta,features,gate=head(h,values[1],values[2],values[3][:,0])
    assert not delta.any() and not gate.any() and not head.classify(context,features,gate).any()


def test_origin_permutation_and_particle_permutation_with_active_heads():
    values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    torch.manual_seed(2);head=OriginHead();other=deepcopy(head)
    with torch.no_grad():
        for m in (head.particle_out,head.output):m.weight.normal_(std=.02);m.bias.fill_(.02)
    other.load_state_dict(head.state_dict());order=torch.tensor([2,0,3,1,4,5])
    with torch.no_grad():other.queries.copy_(other.queries[order])
    h=torch.randn(2,7,128);context=torch.randn(2,128)
    d,f,g=head(h,values[1],values[2],values[3][:,0]);dd,ff,gg=other(h,values[1],values[2],values[3][:,0])
    for a,b in ((d,dd),(f,ff),(g,gg),(head.classify(context,f,g),other.classify(context,ff,gg))):
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    perm=torch.tensor([2,0,5,1,6,3,4])
    dd,ff,gg=head(h[:,perm],values[1][:,:,perm],values[2][:,:,perm],values[3][:,0,perm])
    torch.testing.assert_close(d[:,perm],dd,atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(f,ff,atol=2e-6,rtol=2e-5)


def test_failures_detected_before_backward_or_optimizer():
    row=V.failures(torch.device('cpu'))
    assert row['passed'] and row['non_spd_rejected'] and row['optimizer_not_advanced']


def test_checkpointed_and_uncheckpointed_stage_values_gradients():
    values,_=R.tensors(R.fixed_batch(1,5),torch.device('cpu'))
    a=OriginHead(checkpointed=True);b=deepcopy(a);b.checkpointed=False
    with torch.no_grad():
        a.particle_out.weight.normal_(std=.02);a.output.weight.normal_(std=.02)
    b.load_state_dict(a.state_dict());h=torch.randn(1,5,128,requires_grad=True);z=torch.randn(1,128)
    def run(head):
        d,f,g=head(h,values[1],values[2],values[3][:,0]);v=d.square().mean()+head.classify(z,f,g).square().mean()
        v.backward();return d.detach(),[p.grad.clone() for p in head.parameters()]
    x,gx=run(a);y,gy=run(b)
    torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-5)
    for p,q in zip(gx,gy):torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires allocated GH200; not locally demonstrated')
def test_remote_native_amp_and_active_fp32_fp64_boundary():
    assert V.identity(torch.device('cuda'),amp=True)['passed']
    assert V.active_parity(torch.device('cuda'),amp=True)['passed']
