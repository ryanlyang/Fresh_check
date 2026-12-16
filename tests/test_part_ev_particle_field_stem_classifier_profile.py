"""Approved scope only; original Tigris/SPORC and mathematical values preserved."""
from copy import deepcopy
import pytest
import torch
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_particle_field import model as original,config as B,precision as BP
from part_ev_particle_field_sporc import config as SP
from part_ev_particle_field_stem_classifier import model as M,config as C,precision as P,runtime as R
from part_ev_particle_field_stem_classifier.precision_policy import PROFILE,VERSION

torch.set_num_threads(2)

def test_fixed_recipe_resource_numerical_rules_and_original_profiles_unchanged():
    for name in ('COUNTS','TENSORS','CLASSES','PLATFORM','POLICY','PARITY','MINUTES','DEFAULT_ALLOCATION_HOURS','PROFILE_SCOPES'):
        assert getattr(C,name)==getattr(B,name)
    assert C.recipe()==B.recipe() and C.budget()==B.budget()
    assert C.science_hash()!=B.science_hash() and C.SCHEMA=='part_ev_particle_field_stem_classifier_v1'
    assert M.deployment()['schema']=='particle_field_stem_classifier_deployment_v1'
    assert C.SCIENCE==dict(B.SCIENCE,precision='stem_classifier_fp32_other_scalar_fp16_field_fp32_geometry_amplitude_fp64_v1',precision_exception=VERSION)
    assert SP.SCIENCE['architecture']==B.SCIENCE
    assert 'precision_exception' not in B.SCIENCE and 'precision_exception' not in SP.SCIENCE['architecture']
    assert C.POLICY is not B.POLICY and C.PLATFORM is not B.PLATFORM

@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_initializer_rng_all_values_and_gradients_match_original_outside_amp(dtype):
    a=M.build_model(trim=False,checkpointed=False).to(dtype).eval()
    b=original.build_model(trim=False,checkpointed=False).to(dtype).eval()
    assert M.inventory(a)==original.inventory(b)
    assert all(torch.equal(v,b.state_dict()[n]) for n,v in a.state_dict().items())
    assert {n for n,m in a.named_modules() if isinstance(m,M.ScopedFP32Linear)}=={'embed1','embed2','classifier1','classifier2'}
    assert {n for n,m in b.named_modules() if isinstance(m,M.ScopedFP32Linear)}==set()
    from part_ev_particle_field.fixtures import core
    x,p,mask=core(2,3,dtype=dtype,seed=618);x.requires_grad_();p.requires_grad_()
    before=capture_rank_state(a);y=a.forward_core(x,p,mask)
    grads=torch.autograd.grad(y.square().sum(),(*a.parameters(),x,p))
    after=capture_rank_state(a);restore_rank_state(b,before)
    z=b.forward_core(x,p,mask);other=torch.autograd.grad(z.square().sum(),(*b.parameters(),x,p))
    torch.testing.assert_close(y,z,atol=0,rtol=0)
    for actual,expected in zip(grads,other):torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    from part_ev_particle_field_stem_classifier.restart import compare
    compare(after,capture_rank_state(b),exact=True)

def test_actual_amp_named_operands_gelu_and_original_factory_separation():
    model=M.build_model(trim=False,checkpointed=False).eval()
    xs,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with P.audit_precision(model,expected_dtype=torch.float16) as row:
        with torch.autocast('cpu',dtype=torch.float16):out=model(*xs)
    assert out.dtype==torch.float32 and row['training_precision_profile']==PROFILE
    assert len(row['linear_gemms']['forward'])==77
    acts=row['observed_activations']['forward']
    assert {n for n,d in acts.items() if d=='torch.float32'}=={'embed1','embed2','classifier1','classifier2'}
    assert row['gelus']['forward']['embed1']=='torch.float32'
    assert row['gelus']['forward']['classifier1']=='torch.float32'
    baseline=original.build_model(trim=False,checkpointed=False).eval()
    with BP.audit_precision(baseline,expected_dtype=torch.float16) as old:
        with torch.autocast('cpu',dtype=torch.float16):baseline(*xs)
    assert all(d=='torch.float16' for d in old['observed_activations']['forward'].values())
    with pytest.raises(ValueError,match='Actual Tigris stem/classifier-profile'):
        with P.audit_precision(baseline,expected_dtype=torch.float32):pass


@pytest.mark.parametrize('n,seed',[(3,8713),(7,1770)])
def test_persistent_scope_matches_existing_diagnostic_values_all_parameter_and_input_gradients(n,seed):
    from scripts import diagnose_part_ev_particle_field_precision_isolation as diagnostic
    from part_ev_particle_field.fixtures import core
    candidate=M.build_model(trim=False,checkpointed=False).eval()
    base=original.build_model(trim=False,checkpointed=False).eval()
    x,p,mask=core(2,n,dtype=torch.float32,seed=seed);x.requires_grad_();p.requires_grad_()
    with torch.autocast('cpu',dtype=torch.float16):a=candidate.forward_core(x,p,mask)
    with diagnostic.precision_scope(base,'stem_classifier_fp32'),torch.autocast('cpu',dtype=torch.float16):
        b=base.forward_core(x,p,mask)
    assert a.dtype==b.dtype==torch.float32
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    target=torch.tensor([0,9])
    first=torch.autograd.grad(torch.nn.functional.cross_entropy(a,target),(*candidate.parameters(),x,p))
    other=torch.autograd.grad(torch.nn.functional.cross_entropy(b,target),(*base.parameters(),x,p))
    assert len(first)==229
    for actual,expected in zip(first,other):torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_old_stem_factory_and_classifier_markers_cannot_claim_combined_profile():
    from part_ev_particle_field_stem import model as stem,precision as old_precision
    old=stem.build_model(trim=False,checkpointed=False)
    with pytest.raises(ValueError):
        with P.audit_precision(old,expected_dtype=torch.float16):pass
    current=M.build_model(trim=False,checkpointed=False)
    with pytest.raises(ValueError):
        with old_precision.audit_precision(current,expected_dtype=torch.float16):pass
    for name in ('embed1','embed2','classifier1','classifier2'):
        current=M.build_model(trim=False,checkpointed=False)
        getattr(current,name).__class__=torch.nn.Linear
        with pytest.raises(ValueError):current.validate_buffers()

@pytest.fixture(scope='module')
def trained_trace():
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    return R.step(model,opt,scaler,xs,y,0,amp=False,audit=True)['precision']

@pytest.mark.parametrize('fault',['manifest','stem_operand','missing_map','extra_map','recompute','gelu'])
def test_changed_precision_evidence_cannot_admit(trained_trace,fault):
    row=deepcopy(trained_trace)
    if fault=='manifest':row['training_precision_profile']={}
    elif fault=='stem_operand':row['linear_gemms']['forward']['embed1']={'aten.addmm.default:torch.float16,torch.float16,torch.float16->torch.float32':1}
    elif fault=='missing_map':row['linear_gemms']['forward'].pop('classifier2')
    elif fault=='extra_map':row['linear_gemms']['forward']['unknown']={}
    elif fault=='recompute':row['linear_gemms']['recompute'].pop('blocks.0.up')
    elif fault=='gelu':row['gelus']['forward']['embed1']='torch.float16'
    with pytest.raises(ValueError):P.validate(row,'torch.float32',candidate=True,backward=True)

def test_model_marker_and_wrong_stem_class_reject_before_computation():
    model=M.build_model(trim=False);model.training_precision_profile='original'
    with pytest.raises(ValueError,match='stem/classifier precision'):model.validate_buffers()
    model.training_precision_profile=VERSION;model.embed1.__class__=torch.nn.Linear
    with pytest.raises(ValueError,match='stem/classifier precision'):model.validate_buffers()

def test_launch_profile_is_mandatory_even_after_resealing_and_old_routes_reject(tmp_path,monkeypatch):
    from scripts import submit_part_ev_particle_field_stem_classifier as CLI
    from part_ev_particle_field_stem_classifier import protocol as policy,frozen_route as route
    from part_ev_particle_field import frozen_route as old_route
    root=tmp_path/'repo';output=root/'checkpoints/part_ev_particle_field_stem_classifier/run';source=output/'source'
    (source/'part_ev_particle_field_stem_classifier').mkdir(parents=True)
    (source/'part_ev_particle_field_stem_classifier/config.py').write_text('# Labelled metadata fixture, not executed\n')
    (source/'scripts').mkdir();(source/'scripts/run_part_ev_particle_field_stem_classifier.py').write_text('# fixture\n')
    policy.write(output/'source_manifest.json',policy.inventory(source))
    monkeypatch.setattr(CLI,'ROOT',root)
    launch=CLI.proposal(CLI.parse(['--mode','plan','--output',str(output)]),inspect_environment=False)
    launch.update(source_sha256=policy.verify_snapshot(output),allocation_limit_hours=480)
    original=policy.hashed(launch);policy.write(output/'launch.json',original)
    assert policy.load_launch(output)==original
    assert route.load(output,platform='tigris')==original
    with pytest.raises(ValueError):route.load(output,platform='sporc')
    with pytest.raises(ValueError):old_route.load(output,platform='tigris')
    for fault in ('missing','classifier','original_schema','science'):
        changed=deepcopy(launch)
        if fault=='missing':changed.pop('training_precision_profile')
        elif fault=='classifier':changed['training_precision_profile']['fp32_linear_modules']=['classifier1']
        elif fault=='original_schema':changed['schema']=B.SCHEMA
        else:changed['science_sha256']=B.science_hash()
        policy.write(output/'launch.json',policy.hashed(changed))
        with pytest.raises(ValueError):policy.load_launch(output)
