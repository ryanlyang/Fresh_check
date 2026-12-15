"""Serialized equality and closed, independently healthy trajectory extrema."""
from copy import deepcopy
import pytest
import torch
from part_ev_latent_forest import runtime as R,health as H,restart as S

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def observed():
    m,o,s=R.fresh('forest',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(4,3),torch.device('cpu'))
    return R.step(m,o,s,xs,y,0,audit=True,amp=False)['diagnostics']

def test_complete_actual_health_record_and_exact_roundtrip(observed):
    assert H.validate(observed)
    S.compare(deepcopy(observed),observed,exact=True)
    assert len(observed['gradients'])==308

@pytest.mark.parametrize('fault',['field','count','root','variance','entropy','residual','unknown','gradient','finite','overflow','pairs'])
def test_missing_unknown_or_invalid_records_are_rejected(observed,fault):
    r=deepcopy(observed)
    if fault=='field':r['health'].pop('distinct')
    elif fault=='count':r['summary']['alpha']['count']+=1
    elif fault=='root':r['summary']['q']['minimum']=0
    elif fault=='variance':r['summary']['variance_fraction']['minimum']=-.1
    elif fault=='entropy':r['summary']['entropy_fraction']['maximum']=2.
    elif fault=='residual':r['health']['residual']['maximum']=1e-3
    elif fault=='unknown':r['summary']['other']={}
    elif fault=='gradient':r['gradients'].pop(next(iter(r['gradients'])))
    elif fault=='finite':next(iter(r['gradients'].values()))['finite']=False
    elif fault=='overflow':r['gradient_overflow']=True
    else:r['population']['valid_pairs']=-1
    with pytest.raises(ValueError):H.validate(r)

def test_only_declared_recomputed_extrema_may_differ_and_all_differences_recorded(observed):
    r=deepcopy(observed);r['health']['residual']['maximum']+=1e-14
    differences=H.compare_observations(r,observed)
    assert differences==[dict(path='health.residual.maximum',actual=r['health']['residual']['maximum'],reference=observed['health']['residual']['maximum'])]
    with pytest.raises(ValueError):S.compare(r,observed,exact=True)
    errors={};S.compare(r,observed,path='state.last_health',errors=errors)
    assert H.verify_recorded_pair(r,observed,errors)==differences
    with pytest.raises(ValueError):H.verify_recorded_pair(r,observed,{})
    r['population']['singletons']+=1
    with pytest.raises(ValueError):H.compare_observations(r,observed)

def test_optimizer_cache_float_bounds_do_not_waive_integer_steps_or_immediate_equality():
    expected={'inner':{'param_groups':[{'buffer':[[6,1.2,.02]]}]}}
    actual=deepcopy(expected);actual['inner']['param_groups'][0]['buffer'][0][1]+=1e-6
    S.compare(actual,expected)
    with pytest.raises(ValueError):S.compare(actual,expected,exact=True)
    actual['inner']['param_groups'][0]['buffer'][0][1]+=1e-3
    with pytest.raises(ValueError):S.compare(actual,expected)
    actual=deepcopy(expected);actual['inner']['param_groups'][0]['buffer'][0][0]=7
    with pytest.raises(ValueError):S.compare(actual,expected)
