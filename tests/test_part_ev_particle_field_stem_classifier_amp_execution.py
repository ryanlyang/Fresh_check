"""Actual CPU FP16 emulation, never GH200 or production admission evidence."""
from copy import deepcopy
import pytest
import torch
from part_ev_particle_field_stem_classifier import model as M,precision as P,fixtures


@pytest.fixture(scope='module')
def trace():
    torch.set_num_threads(2)
    model=M.build_model(trim=False,checkpointed=True).train()
    x,p,mask=fixtures.core(2,7,dtype=torch.float32,seed=1770)
    x.requires_grad_();p.requires_grad_()
    with P.audit_precision(model,expected_dtype=torch.float16) as row:
        with torch.autocast('cpu',dtype=torch.float16):
            out=model.forward_core(x,p,mask)
            loss=torch.nn.functional.cross_entropy(out,torch.tensor([0,9]))
        with P.backward_phase():loss.backward()
    assert out.dtype==torch.float32 and x.grad is not None and p.grad is not None
    assert all(v.grad is not None and v.grad.dtype==torch.float32 and bool(v.grad.isfinite().all()) for v in model.parameters())
    return row


def test_actual_mixed_checkpoint_recomputation_and_named_head_precision(trace):
    P.validate(trace,'torch.float16',candidate=True,backward=True)
    assert len(trace['linear_gemms']['forward'])==77
    assert len(trace['linear_gemms']['recompute'])==72
    expected={'embed1','embed2','classifier1','classifier2'}
    assert {n for n,d in trace['observed_activations']['forward'].items() if d=='torch.float32'}==expected
    assert {n for n,d in trace['gelus']['forward'].items() if d=='torch.float32'}=={'embed1','classifier1'}
    assert all(d=='torch.float16' for d in trace['observed_activations']['recompute'].values())


@pytest.mark.parametrize('fault',['classifier_gemm','classifier_gelu','missing_backward','missing_recompute','extra_fp32_map'])
def test_extra_or_missing_precision_scope_cannot_pass(trace,fault):
    row=deepcopy(trace)
    if fault=='classifier_gemm':row['linear_gemms']['forward']['classifier2']={'aten.addmm.default:torch.float16,torch.float16,torch.float16->torch.float32':1}
    elif fault=='classifier_gelu':row['gelus']['forward']['classifier1']='torch.float16'
    elif fault=='missing_backward':row['kernels'].pop('backward')
    elif fault=='missing_recompute':row['linear_gemms']['recompute'].pop('blocks.11.down')
    else:row['observed_activations']['forward']['blocks.0.up']='torch.float32'
    with pytest.raises(ValueError):P.validate(row,'torch.float16',candidate=True,backward=True)
