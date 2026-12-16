"""Inherited substantive baseline checks, applied to the independent stem variant."""
"""Actual full model/optimizer and CPU precision; no manufactured GH200 proof."""
from copy import deepcopy
import pytest
import torch
from part_ev_particle_field_stem_classifier.model import build_model,ParticleFieldTransformer
from part_ev_particle_field_stem_classifier import runtime as R,verification as V,fixtures,precision
from part_ev_particle_field_stem_classifier.observations import collect,PHASE

torch.set_num_threads(1)

def test_private_initializer_preserves_global_rng_and_exact_full_model_bytes():
    torch.manual_seed(77);before=torch.get_rng_state().clone();a=build_model(trim=False)
    assert torch.equal(before,torch.get_rng_state())
    b=build_model(trim=False)
    assert all(torch.equal(v,b.state_dict()[name]) for name,v in a.state_dict().items())
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in a.modules())

def test_complete_full_depth_independent_values_and_all_227_gradients():
    from part_ev_particle_field_stem_classifier.evidence import validate_active_numerics
    row=V.active(torch.device('cpu'))
    assert row['gradient_tensors']==227 and len(row['active_parameters'])==227
    assert all(r['maximum_tolerance_ratio']<=1 for r in row['gradients'].values())
    for case in row['cases']:
        validate_active_numerics(case,set(row['gradients']),amp=False)
        assert len(case['cross_entropy']['gradients'])==227
        for fault in ('inventory','loss','targets'):
            bad=deepcopy(case)
            if fault=='inventory':bad['cross_entropy']['gradients'].pop('embed1.bias')
            if fault=='loss':bad['cross_entropy']['loss']['actual']+=1.
            if fault=='targets':bad['cross_entropy']['targets']=[1,9]
            with pytest.raises(ValueError):validate_active_numerics(bad,set(row['gradients']),amp=False)

def test_actual_checkpoint_eager_rng_input_gradients_two_graphs_and_diagnostic_purity():
    row=V.execution(torch.device('cpu'))
    assert all(row[k] for k in ('checkpoint_rng_exact','two_graphs','native_trimmer_exact','recompute_exception_cleanup','diagnostics_not_double_counted'))
    assert set(row['input_gradients'])=={'ordinary','momentum'} and PHASE.get()=='forward'

def test_real_full_ranger_learning_and_separate_fresh_repeat():
    model,opt,scaler,row=V.learning(torch.device('cpu'))
    assert row['successful_updates']==16 and len(row['changed_parameters'])==227
    assert row['final_loss_mean']<row['initial_loss_mean'] and row['fresh_repeat']['passed']
    precision.validate(row['history'][0]['precision'],'torch.float32',candidate=True,backward=True)

def test_cpu_actual_scaler_overflow_preserves_full_ranger_state():
    row=V.overflow(torch.device('cpu'))
    assert row['optimizer_exact'] and row['lookahead']==1 and row['final_scale']==row['initial_scale']/2

def test_public_failures_and_no_silent_negative_energy_repair():
    row=V.failures(torch.device('cpu'))
    assert set(row['cases'])=={'empty','nan','inf','shape','negative_energy','basis_buffer'}

@pytest.mark.parametrize('n',[1,2,17,65,97,128])
def test_mask_holes_wrapped_copies_and_zero_masked_gradients(n):
    model=ParticleFieldTransformer(width=8,depth=2,channels=4,rank=2,eta_modes=3,phi_frequencies=2,trim=False).double().eval()
    x,p,mask=fixtures.core(2,n);x.requires_grad_();p.requires_grad_()
    y,h,_,_=model.forward_core(x,p,mask,return_states=True)
    xg,pg=torch.autograd.grad(y.sum(),(x,p))
    assert not bool(h[~mask].count_nonzero()) and not bool(xg[~mask].count_nonzero()) and not bool(pg[~mask].count_nonzero())
    corrupted=x.detach().clone();corrupted[~mask]=float('nan');vp=p.detach().clone();vp[~mask]=float('inf')
    torch.testing.assert_close(model.forward_core(corrupted,vp,mask),y,rtol=1e-8,atol=1e-10)

def test_fixed_geometry_buffers_and_scalar_input_order():
    m=build_model(trim=False,checkpointed=False).eval();xs,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    expected=m.forward_core(torch.cat((xs[1],xs[0]),1).transpose(1,2),xs[2].transpose(1,2),xs[3][:,0])
    torch.testing.assert_close(m(*xs),expected,rtol=0,atol=0)
    m.basis_spec[0]=.4
    with pytest.raises(ValueError,match='basis'):m(*xs)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='Allocated GH200 AMP/backward/capacity evidence remains remote-only')
def test_actual_allocated_gh200_amp_and_recomputation(tmp_path):
    assert 'GH200' in torch.cuda.get_device_name(0)
    from part_ev_particle_field_stem_classifier import amp_policy as A,config as C,forward_policy as F
    import os
    device=torch.device('cuda')
    spec=dict(amp_gradient_policy=A.PROFILE,amp_forward_policy=F.PROFILE,training_precision_profile=C.TRAINING_PRECISION_PROFILE,content_hash='a'*64,source_sha256='b'*64,
        science_sha256=C.science_hash(),environment={'fixture':'allocated_GPU_test_not_production_admission'},
        initial_parameter_sha256={'candidate':R.parameter_digest(build_model(trim=False))})
    identity=A.binding(spec,platform='tigris',rank=0,job_id=os.environ['SLURM_JOB_ID'],gpu={'name':torch.cuda.get_device_name(0)})
    V.active(device,amp=True,packet_root=tmp_path,identity=identity);V.execution(device)
    _,_,_,row=V.learning(device)
    precision.validate(row['history'][0]['precision'],'torch.float16',candidate=True,backward=True)
