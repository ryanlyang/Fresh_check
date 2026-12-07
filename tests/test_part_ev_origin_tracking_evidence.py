"""Reject invalid raw evidence even before any future geometry admission."""
from copy import deepcopy
import pytest
from part_ev_origin_tracking import evidence as E,protocol as P
from part_ev_origin_tracking.config import HEAD_LINEARS


def test_sensitive_precision_requires_observed_fp64_not_a_pass_flag():
    names=['native.linear']+['mod.origin_tracking.'+n for n in HEAD_LINEARS]
    spec=dict(linear_inventories={'tracking':names})
    row=dict(passed=True,expected_activation_dtype='torch.float16',parameter_dtypes=['torch.float32'],
        observed_activations={n:'torch.float32' if n.startswith('mod.origin_tracking.') else 'torch.float16' for n in names},
        sensitive=deepcopy(E.SENSITIVE))
    E.precision(row,'torch.float16','tracking',spec)
    for key in ('measurements','fits','deleted','solves'):
        bad=deepcopy(row);bad['sensitive'][key]=['torch.float32']
        with pytest.raises(ValueError):E.precision(bad,'torch.float16','tracking',spec)
    bad=deepcopy(row);bad['observed_activations'].pop(names[0])
    with pytest.raises(ValueError):E.precision(bad,'torch.float16','tracking',spec)


def test_missing_correctness_families_cannot_be_hidden_by_green_summary():
    with pytest.raises(ValueError):E.validate_checks({'math':dict(passed=True)},{})


@pytest.mark.parametrize('counter,scale,skipped',[(1,128.,1),(0,64.,0),(1,64.,0)])
def test_discrete_update_schedule_must_match_scaler_and_ranger(counter,scale,skipped):
    row=dict(attempt=1,skipped=skipped,lookahead=counter,scale=scale,loss=1.,learning_rate=.001,gradient_norm=1.)
    with pytest.raises(ValueError):E.history([row],1,0,128.)


def test_tampered_and_complete_only_evidence_rejected_without_scientific_audit():
    for row in (dict(complete=True,passed=True),P.hashed(dict(complete=True,passed=True))):
        summary=E.summarize(row,{},dict())
        assert not summary['passed'] and not summary['authorizes_training']
        assert summary['recommendation'] is None
