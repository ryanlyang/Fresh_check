import copy
import random
import numpy as np
import pytest
import torch
from part_ev_modes import model as M,verification as V,runtime as R,diagnostics as D
from part_ev_modes.head import initialize
from part_ev_modes.observations import collect
from part_ev_modes.precision import audit_precision
from part_ev_modes.restart import compare
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_fullscale.optimizer import optimizer_metadata
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_modes.config import recipe
from part_ev_state_compare.model import state_branches

@pytest.fixture(autouse=True)
def threads():
    n=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)

def test_initialization_native_rng_parameters_body_order_counts_and_qr():
    R.seed_everything(101);native=M.build_model('control');rng=capture_rank_state(native)
    R.seed_everything(101);candidate=M.build_model();compare(capture_rank_state(candidate),rng,exact=True)
    assert candidate.architecture==native.architecture and candidate.study_architecture==native.study_architecture
    a={n:p for n,p in native.state_dict().items() if not M.head_key(n)}
    b={n:p for n,p in candidate.state_dict().items() if not M.head_key(n)};compare(a,b,exact=True)
    assert sum(p.numel() for p in candidate.parameters())==2331303
    assert len(state_branches(candidate))==8 and all(s.output.shape[-1]==32 for s in state_branches(candidate))
    names=list(dict(candidate.named_parameters()))
    assert [n for n in names if M.head_key(n)]==['mod.fc.prototypes','mod.fc.class_bias','mod.fc.raw_scale']
    assert [n for n in names if not M.head_key(n)]==[n for n,p in native.named_parameters() if not M.head_key(n)]
    bank,meta=initialize(101);assert meta==candidate.mod.fc.initialization
    torch.testing.assert_close(bank@bank.transpose(-1,-2),torch.eye(4).expand(10,4,4),atol=1e-6,rtol=0)
    compare(capture_rank_state(candidate),rng,exact=True)
    row=optimizer_metadata(candidate,build_optimizer(candidate,recipe()))
    assert row['parameters']==2331303 and row['groups'][0]['parameter_names']==names

def test_common_native_features_and_probe_gradients_not_candidate_logit_identity():
    row=V.initial_identity(torch.device('cpu'),0,1)
    assert row['common_z_probe'] and not row['compares_logits']

def test_actual_ce_all_head_backbone_state_gradients_and_precision():
    assert V.active_parity('modes',torch.device('cpu'),0,1)['gradients']==286
    base=M.build_model(trim=False);base.eval();values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with torch.no_grad(),audit_precision(base,expected_dtype=torch.float32) as row:base(*values)
    assert row['passed'] and row['fp32_exceptions']==['whole_mod.fc']

def test_no_retained_graph_two_forwards_exception_cleanup_and_strict_exports():
    base=M.build_model(trim=False);values,_=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    first=base(*values);second=base(*values);(first.square().mean()+second.square().mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in base.parameters())
    assert base._state_pair_cache.stem is None
    def fail(*a):raise RuntimeError('head fixture')
    h=base.mod.fc.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError,match='fixture'):base(*values)
    finally:h.remove()
    assert base._state_pair_cache.stem is None and base.mod.pair_embed._trimmed_mask is None
    assert not any(k.startswith('last_') for k in vars(base.mod.fc))
    clone=M.build_model(trim=False);clone.load_state_dict(base.state_dict(),strict=True)
    with pytest.raises(RuntimeError):clone.load_state_dict(M.build_model('control').state_dict(),strict=True)
    with pytest.raises(ValueError):M.build_model('selected')
    clone.mod.for_inference=True
    with pytest.raises(ValueError,match='logits'):clone(*values)

def test_mode_observation_and_interventions_restore_weights_rng_flags():
    base=M.build_model(trim=False);rng=capture_rank_state(base);state=copy.deepcopy(base.state_dict())
    row=D.sample(base,torch.device('cpu'))
    assert set(row['interventions'])=={'collapse_first','mean_direction','half_scale'}
    assert all(v>=0 for v in row['summary']['specialization'])
    compare(base.state_dict(),state,exact=True);compare(capture_rank_state(base),rng,exact=True)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='Actual AMP gates run in queued two-A100 benchmark')
def test_actual_cuda_amp_features_active_all_gradients_and_head_precision():
    device=torch.device('cuda',0)
    assert V.initial_identity(device,0,1,amp=True)['common_z_probe']
    assert V.active_parity('modes',device,0,1,amp=True)['gradients']==286
    base=M.build_model(trim=False).to(device);values,_=R.tensors(R.fixed_batch(2,7),device)
    from part_ev_screen.precision import model_precision
    with model_precision(base,device,training=True),audit_precision(base,expected_dtype=torch.float16) as row:base(*values)
    assert row['sensitive']['similarities']==['torch.float32']
