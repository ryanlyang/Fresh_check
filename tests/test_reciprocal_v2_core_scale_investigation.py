from copy import deepcopy
import json

import pytest
import torch
from scripts import investigate_part_ev_reciprocal_v2_core_scaling as I
from part_ev_reciprocal_refinement_v2 import core_probe as C


@pytest.mark.parametrize('scalar',[True,False])
def test_adopted_scale_execution_matches_frozen_role_exactly(scalar):
    torch.set_num_threads(2);before=deepcopy(C.QUALIFICATION);case=(3,2409,.01)
    expected=C.role(case,torch.device('cpu'),scalar=scalar,amp=True)
    actual=I.role(C,case,C.LOSS_SCALE,scalar=scalar)
    for key in ('force','output'):assert torch.equal(actual[key],expected[key])
    for key in ('gradients','scaled_gradients'):
        assert all(torch.equal(a,e) for a,e in zip(actual[key],expected[key]))
    assert C.QUALIFICATION==before and C.LOSS_SCALE==2**-20


def test_half_matrix_trace_counts_real_rounding_underflow_without_substitution():
    a=torch.full((2,3),1e-5,dtype=torch.float16);b=torch.full((3,4),1e-5,dtype=torch.float16)
    expected=a@b;trace=I.trace_mode()
    with trace:actual=a@b
    assert torch.equal(actual,expected) and len(trace.rows)==1
    row=trace.rows[0]
    assert row['nonzero_wide_to_zero_output']==8 and row['input_subnormals']==[6,12]
    assert row['differs_from_fp64_then_half']==0


def test_exact_observation_guard_detects_signed_zero_and_scalar_bits():
    assert torch.equal(torch.tensor(0.),torch.tensor(-0.))
    assert not I.same_bits(torch.tensor(0.),torch.tensor(-0.))
    assert I.same_bits(torch.tensor(2.),torch.tensor(2.))
    assert not I.same_bits(torch.ones(1),torch.ones(1,dtype=torch.float64))


def test_real_outer_backward_trace_preserves_all_values_and_gradients():
    torch.set_num_threads(2);case=(7,4291,0.)
    a=I.role(C,case,C.LOSS_SCALE,scalar=True)
    b=I.role(C,case,C.LOSS_SCALE,scalar=True,trace=True)
    assert b['outer_half_matmuls']
    for key in ('force','output'):assert I.same_bits(a[key],b[key])
    for key in ('gradients','scaled_gradients'):
        assert all(I.same_bits(x,y) for x,y in zip(a[key],b[key]))


def test_scale_controls_preserve_forward_and_original_policy():
    torch.set_num_threads(2);before=deepcopy(C.QUALIFICATION);called=[]
    rows=I.study(C,cases=[(3,2409,.01)],powers=(-20,-19,-18),progress=lambda a,b:called.append((a,b)))
    assert called==[(1,1)] and rows[0]['forward_identical_across_scales']
    assert [r['power'] for r in rows[0]['controls']]==[-20,-19,-18]
    assert C.QUALIFICATION==before and C.LOSS_SCALE==2**-20
    summary=I.summarize_cases(rows,powers=(-20,-19,-18))
    assert all(r['cases']==1 for r in summary)
    assert len(I.POWERS)==7 and len(C.cases())==80


def test_nonfinite_diagnostics_remain_failures_and_serialize_without_nan():
    value=dict(force=torch.ones(2,1,128),output=torch.ones(2,1,128),gradients=[torch.ones(1) for _ in C.NAMES])
    bad=deepcopy(value);bad['gradients'][0].fill_(float('inf'))
    result=I.diagnostics(C,bad,value)
    assert '/state' in result['failed']
    assert result['roles']['analytic_amp']['nonfinite_leaves']==['state']
    assert result['roles']['analytic_amp']['gradient_l2']['state'] is None
    json.dumps(result,allow_nan=False)


def test_cli_refuses_overwrite_before_loading_original_source(tmp_path,monkeypatch):
    run=tmp_path/'repo/checkpoints/family/run';run.mkdir(parents=True)
    output=tmp_path/'repo/diagnostics/existing.json';output.parent.mkdir();output.write_text('preserve')
    def forbidden(*args):raise AssertionError('Source must not be loaded before output guard')
    monkeypatch.setattr(I.R,'bind',forbidden)
    with pytest.raises(FileExistsError):I.main(['--run',str(run),'--output',str(output)])
    assert output.read_text()=='preserve'
