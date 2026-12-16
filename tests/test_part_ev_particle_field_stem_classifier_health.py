"""Inherited substantive baseline checks, applied to the independent stem variant."""
"""Closed health policy, using real CPU observations and labelled crossing fixtures."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from part_ev_particle_field_stem_classifier import health as H,runtime as R,restart as S
from part_ev_particle_field_stem_classifier.observations import raw_capture

torch.set_num_threads(1)

@pytest.fixture(scope='module')
def observed():
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(2,7),torch.device('cpu'))
    with raw_capture() as raw:row=R.step(model,opt,scaler,xs,y,0,audit=True,amp=False)
    H.validate(row['diagnostics'])
    assert len(raw)==25 and len(row['diagnostics']['gradients'])==227
    return row['diagnostics'],raw

@pytest.mark.parametrize('fault',['schema','block','field','gradient','sum','floor','support','density','local','rms','nan','overflow'])
def test_missing_nonfinite_and_physically_invalid_health_is_rejected(observed,fault):
    row=deepcopy(observed[0]);block=row['blocks']['0']
    if fault=='schema':row['extra_unversioned']=True
    if fault=='block':row['blocks'].pop('11')
    if fault=='field':block['field'].pop('imag_response')
    if fault=='gradient':row['gradients'].pop(next(iter(row['gradients'])))
    if fault=='sum':block['measures']['sum_error']['maximum']=2.1e-5
    if fault=='floor':block['measures']['floor_margin']['minimum']=-2.1e-5
    if fault=='support':block['measures']['support_upper_error']['maximum']=2.1e-5
    if fault=='density':block['field']['constant_error']['maximum']=2.1e-5
    if fault=='local':block['local']['contrast']['maximum']=2.1
    if fault=='rms':block['normalization']['denominator']['minimum']=0.
    if fault=='nan':block['field']['coefficient']['maximum']=float('nan')
    if fault=='overflow':row['gradient_overflow']=True;row['skipped']=0
    with pytest.raises(ValueError):H.validate(row)

@pytest.mark.parametrize('fault',['input','population','count','threshold_population','gradient_elements'])
def test_identity_and_discrete_computation_inventories_remain_exact(observed,fault):
    reference=observed[0];row=deepcopy(reference)
    if fault=='input':row['input_sha256']='f'*64
    if fault=='population':row['population']['eta_tails']+=1
    if fault=='count':row['blocks']['0']['field']['coefficient']['count']+=1
    if fault=='threshold_population':row['gate_saturated']['population']+=1
    if fault=='gradient_elements':row['gradients'][next(iter(row['gradients']))]['elements']+=1
    H.validate(row)
    with pytest.raises(ValueError):H.compare_observations(row,reference)

def test_valid_floating_observation_differences_are_retained_not_tensor_waivers(observed):
    reference=observed[0];row=deepcopy(reference)
    row['blocks']['0']['field']['coefficient']['maximum']+=1e-7
    differences=H.compare_observations(row,reference)
    assert differences==[dict(path='blocks.0.field.coefficient.maximum',actual=row['blocks']['0']['field']['coefficient']['maximum'],
        reference=reference['blocks']['0']['field']['coefficient']['maximum'])]
    a=dict(last_health=row,model=torch.tensor([1.]),moment=torch.tensor([1.]))
    b=dict(last_health=reference,model=torch.tensor([1.]),moment=torch.tensor([1.]))
    errors={};S.compare(a,b,errors=errors);assert errors['health_differences']
    for key in ('model','moment'):
        bad=deepcopy(a);bad[key]+=1e-2
        with pytest.raises(ValueError,match='bound'):S.compare(bad,b)
    with pytest.raises(ValueError):S.compare(a,b,exact=True)

def crossing_fixture(observed):
    """Logic fixture derived from an actual row; not an actual hardware drift claim."""
    reference=deepcopy(observed[0]);actual=deepcopy(reference)
    ar=deepcopy(observed[1]);br=deepcopy(ar);path='blocks.0.coefficient_near_zero'
    below=np.float32(1e-6);above=np.nextafter(below,np.float32(np.inf))
    assert float(below)<=1e-6<float(above)
    br[path].flat[0]=below;ar[path].flat[0]=above
    for row,raw in ((actual,ar),(reference,br)):
        x=raw[path].astype(np.float64).ravel();selected=np.abs(x)<=1e-6
        row['blocks']['0']['coefficient_near_zero']=dict(count=int(selected.sum()),population=x.size,examples=x[selected][:4].tolist())
    return actual,reference,ar,br

def test_actual_rounded_predicate_crossings_are_reconstructible(observed):
    actual,reference,ar,br=crossing_fixture(observed)
    with H.comparison_raw(ar,br):differences=H.compare_observations(actual,reference)
    proof=dict(health_differences=[dict(actual=actual,reference=reference,differences=differences)])
    assert differences[0]['crossings']==[dict(index=0,actual=float(ar['blocks.0.coefficient_near_zero'].flat[0]),
        reference=float(br['blocks.0.coefficient_near_zero'].flat[0]))]
    assert H.verify_recorded_pair(actual,reference,proof)==differences
    with pytest.raises(ValueError,match='Missing raw'):H.compare_observations(actual,reference)
    bad=deepcopy(ar);bad['blocks.0.coefficient_near_zero'].flat[0]=br['blocks.0.coefficient_near_zero'].flat[0]
    with H.comparison_raw(bad,br),pytest.raises(ValueError,match='counts'):H.compare_observations(actual,reference)

@pytest.mark.parametrize('fault',['no_crossing','same_value','index','duplicate','non_fp32','unbound'])
def test_forged_threshold_witnesses_do_not_authorize_different_counts(observed,fault):
    actual,reference,ar,br=crossing_fixture(observed)
    with H.comparison_raw(ar,br):differences=H.compare_observations(actual,reference)
    point=differences[0]['crossings'][0]
    if fault=='no_crossing':differences[0]['crossings']=[]
    if fault=='same_value':point['actual']=point['reference']
    if fault=='index':point['index']=ar['blocks.0.coefficient_near_zero'].size
    if fault=='duplicate':differences[0]['crossings'].append(deepcopy(point))
    if fault=='non_fp32':point['actual']+=1e-16
    proof=dict(health_differences=[dict(actual=actual,reference=reference,differences=differences)])
    if fault=='unbound':proof['health_differences'][0]['actual']=deepcopy(reference)
    with pytest.raises(ValueError):H.verify_recorded_pair(actual,reference,proof)
