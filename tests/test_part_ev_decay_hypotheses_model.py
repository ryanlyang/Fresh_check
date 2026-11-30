import copy
from unittest.mock import patch
import pytest
import torch
from part_ev_decay_hypotheses import model as M,verification as V,runtime as R
from part_ev_decay_hypotheses.config import COUNTS
from part_ev_decay_hypotheses.precision import audit_precision
from part_ev_decay_hypotheses.restart import compare,cpu_copy
from part_ev_fullscale.checkpoint import capture_rank_state

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def test_analytic_inventory_single_ownership_native_rng_and_all_eight_state():
    torch.manual_seed(101);control=M.build_model('control');rng=capture_rank_state(control)
    torch.manual_seed(101);candidate=M.build_model();compare(capture_rank_state(candidate),rng,exact=True)
    compare(control.state_dict(),{k:v for k,v in candidate.state_dict().items() if not M.head_key(k)},exact=True)
    assert sum(p.numel() for p in candidate.parameters())==2788358
    assert sum(p.numel() for n,p in candidate.named_parameters() if M.head_key(n))==460896
    head=candidate.mod.decay_hypotheses
    assert sum(p.numel() for p in head.core.parameters())==215936
    assert sum(p.numel() for p in head.pair.parameters())==34624
    assert sum(p.numel() for p in head.nested.parameters())==34880
    assert sum(p.numel() for p in head.twopair.parameters())==34624
    assert sum(p.numel() for p in head.pools.parameters())==30816
    assert len(M.inventory(candidate))==340
    assert all(b.attn.attention.state is not None for b in candidate.mod.blocks)
    torch.testing.assert_close(head.core.seeds.square().mean(-1),torch.ones(8))
    assert not head.output.weight.count_nonzero()
    assert head.core.gru.weight_ih.count_nonzero() and head.hidden.weight.count_nonzero()

def test_native_identity_retained_sources_and_no_zero_correction_bypass():
    assert V.initial_identity(torch.device('cpu'))['whole_head_executed']
    assert V.source_identity(torch.device('cpu'))['retained_vectors']
    assert V.call_audit(torch.device('cpu'))['candidates']==231

def test_active_checkpoint_dense_all_gradients_and_physical_source():
    assert V.active_parity('decay',torch.device('cpu'))['gradients']==340

def test_named_fp32_gru_output_and_fp64_physics_observed():
    base=M.build_model(trim=False);base.eval();values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with torch.no_grad(),audit_precision(base,expected_dtype=torch.float32) as row:base(*values)
    assert row['passed'] and row['sensitive']['physical']==['torch.float64']
    assert row['sensitive']['slot_state']==['torch.float32'] and row['sensitive']['correction']==['torch.float32']

def test_cleanup_exception_then_valid_backward_with_old_traceback_alive():
    base=M.build_model(trim=False);values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with patch.object(base.mod.decay_hypotheses.core,'forward',side_effect=RuntimeError('fixture')):
        with pytest.raises(RuntimeError,match='fixture') as previous:base(*values)
    assert base._state_pair_cache.stem is None
    assert all(b.attn.attention._relation_stem is None for b in base.mod.blocks)
    base(*values).square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in base.parameters())
    assert previous.value is not None

def test_complete_candidate_reload_table_and_scientific_metadata_strictness():
    base=M.build_model(trim=False);other=M.build_model(trim=False)
    other.load_state_dict(base.state_dict(),strict=True)
    with pytest.raises((RuntimeError,ValueError)):other.load_state_dict(M.build_model('control').state_dict(),strict=True)
    broken=cpu_copy(base.state_dict());broken['mod.decay_hypotheses.tables.pair_indices'][0,0]=0
    with pytest.raises(ValueError,match='table changed'):other.load_state_dict(broken,strict=True)
    metadata=M.deployment('decay');assert metadata['decay_hypotheses']['rounds']==3
    assert metadata['decay_hypotheses']['families']=={'pair':21,'nested':105,'twopair':105}
    assert metadata['precision']=='fp32_neural_fp64_physical'

def test_nonfinite_bad_physics_empty_and_feature_only_modes_are_not_native_fallbacks():
    assert V.rejection('decay',torch.device('cpu'))['nonfinite']
    base,model,opt,scaler=R.fresh('decay',torch.device('cpu'),1,trim=False)
    values,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'));values[2][0,3,0]=-1
    with pytest.raises(FloatingPointError):R.step(base,model,opt,scaler,values,y,0,1)
    with pytest.raises(ValueError,match='physical vectors'):base.mod(values[1],None,values[3])
    base.mod.for_inference=True
    with pytest.raises(ValueError,match='physical vectors'):base(*values)

def test_grouping_followup_exact_83_parameter_difference_not_an_automatic_arm():
    from part_ev_decay_hypotheses.grouping_control import GroupingOnlyHead
    from part_ev_decay_hypotheses.head import DecayHead
    from part_ev_decay_hypotheses.config import TASKS
    head=GroupingOnlyHead(checkpointed=False)
    assert sum(p.numel() for p in head.parameters())==460979
    assert sum(p.numel() for p in head.parameters())-sum(p.numel() for p in DecayHead().parameters())==83
    assert not hasattr(head,'tables') and len(TASKS)==2
    h=torch.randn(2,1,128);z=torch.randn(2,128);p=torch.tensor([[[0.,0.,0.,1.]],[[1.,0.,0.,2.]]]);valid=torch.ones(2,1,dtype=torch.bool)
    delta,details=head.forward_details(h,z,p,valid)
    assert delta.isfinite().all() and details[-1] and (details[-2]>0).all()

@pytest.mark.skipif(not torch.cuda.is_available(),reason='GH200 AMP numerical/physical gates run in queued benchmark')
def test_actual_cuda_amp_active_and_zero_initialization():
    assert V.initial_identity(torch.device('cuda'),amp=True)['passed']
    assert V.active_parity('decay',torch.device('cuda'),amp=True)['passed']
