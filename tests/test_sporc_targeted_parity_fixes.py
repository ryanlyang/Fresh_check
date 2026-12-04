"""Producer-specific dtype contract; all other numerical/type gates stay strict."""
import copy
import pytest
import torch
from part_ev_ideas_sporc import logit_identity as L
from part_ev_ideas_sporc.context import Context
from tests.test_part_ev_ideas_sporc_protocol import evidence


def close(a,b,*,amp=False):
    p=Context('hypothesis').config.PARITY;prefix='amp_' if amp else ''
    torch.testing.assert_close(a,b,rtol=p[prefix+'forward_rtol'],atol=p[prefix+'forward_atol'])


def test_hypothesis_expected_mixed_output_dtypes_compare_values_not_storage():
    native=torch.tensor([[.25,-.5]],dtype=torch.float16);candidate=native.float()
    row=L._values(candidate,native,native_dtype=torch.float16,amp=True,
        candidate_actual=True,candidate_expected=False,close=close)
    L.validate(row,amp=True,pair=(True,False))
    with pytest.raises(AssertionError):
        L._values(candidate+.1,native,native_dtype=torch.float16,amp=True,
            candidate_actual=True,candidate_expected=False,close=close)
    for bad in (candidate.half(),candidate.double(),candidate.bfloat16(),candidate*float('nan')):
        with pytest.raises(ValueError,match='producer'):
            L._values(bad,native,native_dtype=torch.float16,amp=True,
                candidate_actual=True,candidate_expected=False,close=close)
    with pytest.raises(ValueError,match='producer'):
        L._values(candidate,native.float(),native_dtype=torch.float16,amp=True,
            candidate_actual=True,candidate_expected=False,close=close)


@pytest.mark.parametrize('method',['transport','decay'])
def test_other_methods_do_not_get_a_dtype_exception(method):
    with pytest.raises(AssertionError,match='dtype'):
        L.compare(torch.ones(2),torch.ones(2,dtype=torch.float16),method=method,amp=True,
            candidate_actual=True,candidate_expected=False,close=close)


@pytest.mark.parametrize('change',[
    lambda r:r.pop('logit_identity'),
    lambda r:r['logit_identity'].update(actual_dtype='torch.float16'),
    lambda r:r['logit_identity'].update(expected_dtype='torch.float32'),
    lambda r:r['logit_identity'].update(comparison_dtype='torch.float16'),
    lambda r:r['logit_identity'].update(candidate_actual=False),
    lambda r:r['logit_identity'].update(policy={}),
])
def test_hypothesis_raw_admission_requires_typed_logit_evidence(change):
    ctx,spec,row,launch=evidence('hypothesis')
    comparison=row['models'][1]['correctness'][1]['checks']['initial_amp_identity']['comparisons']['native_vs_candidate']
    comparison['logit_identity']=copy.deepcopy(comparison['logit_identity']);change(comparison)
    with pytest.raises((ValueError,KeyError)):ctx.evidence.validate(spec,row,launch)


def test_unrelated_science_and_tigris_contracts_do_not_change():
    from part_ev_ideas_sporc.config import configuration as s
    from part_ev_ideas_tigris.config import configuration as t
    from part_ev_class_hypothesis.config import science_hash as h
    from part_ev_depth_routing.config import science_hash as r
    assert s('transport').science_hash()=='ece3fa5539beb5a67372071a18d2e9cfcdee47f7ccc0f10eda981660812bc2f1'
    assert s('decay').science_hash()=='4dbe33b7e53b7bea31d9bf74cb1ffb693920918a2c97b8f63106c0835e97d842'
    assert t('modes').science_hash()=='a43f4ad6f041ae05237b07c62f09bd409a1cbbc9e5e4d95d5a82b5cede41c17b'
    assert t('routing').science_hash()=='953510437ba2c02f0a532961c6a0704d3c89c5ec0be324cf80409360b5f75f2e'
    assert h()=='4e9d618419662b81cccc6acbabf6fd3a5a136aca640957b83cf2a01bd91e5ee5'
    assert r()=='4b67c56c48160901a9337ce24731e478e927523572093fce575785f89dffca81'
    assert s('hypothesis').SCIENCE['logit_identity']==L.POLICY
