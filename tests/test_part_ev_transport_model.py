import copy
import inspect
from unittest.mock import patch
import pytest
import torch
from part_ev_transport import model as M,verification as V,runtime as R
from part_ev_transport.config import COUNTS,SCIENCE
from part_ev_transport.attention import TransportAttention
from part_ev_transport.native_attention import source_identity,arithmetic_fingerprint,AUDITED_ARITHMETIC
from part_ev_transport.observations import collect
from part_ev_transport.precision import audit_precision
from part_ev_transport.restart import compare,cpu_copy
from part_ev_fullscale.checkpoint import capture_rank_state

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def test_counts_ownership_native_initialization_rng_and_all_eight_state():
    torch.manual_seed(101);control=M.build_model('control');rng=capture_rank_state(control)
    torch.manual_seed(101);candidate=M.build_model();compare(capture_rank_state(candidate),rng,exact=True)
    compare(control.state_dict(),{k:v for k,v in candidate.state_dict().items() if not M.head_key(k)},exact=True)
    assert sum(p.numel() for p in candidate.parameters())==COUNTS['transport']==2361414
    assert sum(p.numel() for n,p in candidate.named_parameters() if M.head_key(n))==33952
    assert len(M.inventory(candidate))==len(list(candidate.named_parameters(remove_duplicate=False)))
    for i,b in enumerate(candidate.mod.blocks):
        a=b.attn.attention;assert a.state is not None and a.state.output.shape[-1]==32
        assert isinstance(a,TransportAttention)==(i>=4)
        if i>=4:torch.testing.assert_close(a.transport.gate.sigmoid(),torch.full((8,),.1))

def test_forced_native_does_not_claim_actual_candidate_is_identity():
    assert V.initial_identity(torch.device('cpu'))['forced_native_only']
    control,_,_,_=R.fresh('control',torch.device('cpu'),1,trim=False)
    candidate,_,_,_=R.fresh('transport',torch.device('cpu'),1,trim=False)
    control.eval();candidate.eval();values,_=R.tensors(R.fixed_batch(2,9),torch.device('cpu'))
    with torch.no_grad():assert not torch.equal(control(*values),candidate(*values))

def test_deployed_primitive_single_projection_single_dropout_and_shared_values():
    assert V.primitive(torch.device('cpu'))['shared_weight_object']

def test_active_dense_oracle_all_native_and_new_gradients():
    assert V.active_parity('transport',torch.device('cpu'))['gradients']==301

def test_precision_observed_native_p0_and_four_named_exceptions():
    base=M.build_model(trim=False);base.eval();values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with torch.no_grad(),audit_precision(base,expected_dtype=torch.float32) as precision:base(*values)
    assert precision['passed'] and len(precision['fp32_exceptions'])==4
    assert precision['sensitive']['native_P0']==['torch.float32']

def test_cleanup_success_exception_and_opt_in_observations_have_no_graph():
    base=M.build_model(trim=False);values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with collect() as row:base(*values)
    assert set(row)=={'4','5','6','7'}
    assert base._state_pair_cache.stem is None
    assert all(b.attn.attention._relation_stem is None for b in base.mod.blocks)
    with patch.object(base.mod.blocks[5].attn.attention.transport,'forward',side_effect=RuntimeError('test')):
        with pytest.raises(RuntimeError,match='test'):base(*values)
    assert base._state_pair_cache.stem is None
    assert all(b.attn.attention._relation_stem is None for b in base.mod.blocks)
    # Keep the failed traceback alive while running a new graph: no stale
    # checkpoint saved-tensor hook may intercept its backward.
    base.zero_grad(set_to_none=True)
    base(*values).square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in base.parameters())
    assert not any('dual' in k or 'budget' in k for k in base.state_dict())

def test_empty_and_unsupported_shapes_and_strict_full_export():
    base=M.build_model(trim=False);values,_=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    values[-1][0]=False
    with pytest.raises(ValueError,match='Every jet'):base(*values)
    values[-1]=torch.ones_like(values[-1],dtype=torch.float32)
    base(*values).sum().backward()  # Native ROOT readers may emit numeric 0/1 masks.
    values[-1][0,0,0]=float('nan')
    with pytest.raises(ValueError,match='finite binary'):base(*values)
    native=M.build_model('control')
    with pytest.raises(RuntimeError):base.load_state_dict(native.state_dict(),strict=True)
    metadata=M.deployment('transport');assert metadata['transport']['iterations']==5
    assert metadata!=M.deployment('control') and SCIENCE['blocks']==[4,5,6,7]
    a=base.mod.blocks[4].attn.attention
    q=torch.randn(3,2,128);a.bind(torch.randn(2,64,3,3),torch.ones(2,3,dtype=torch.bool))
    with pytest.raises(ValueError,match='Causal'):a(q,q,q,is_causal=True)
    with pytest.raises(ValueError,match='self-attention'):a(q,q.clone(),q)

def test_source_guard_accepts_only_audited_arithmetic_and_pins_actual_helpers():
    from torch.nn import functional as F
    identity=source_identity();assert len(identity['multi_head_attention_forward'])==64
    source=inspect.getsource(F.multi_head_attention_forward)
    assert arithmetic_fingerprint(source)==AUDITED_ARITHMETIC
    assert arithmetic_fingerprint(source.replace('q_scaled = q *','q_scaled = q /'))!=AUDITED_ARITHMETIC

@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual GH200 AMP gates run in queued benchmark')
def test_cuda_amp_native_and_active_oracles():
    assert V.primitive(torch.device('cuda'),amp=True)['passed']
    assert V.initial_identity(torch.device('cuda'),amp=True)['passed']
    assert V.active_parity('transport',torch.device('cuda'),amp=True)['passed']
