"""Synthetic full-inspection and threshold cases, never remote GPU evidence."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from part_ev_covariance.config import PARITY
from part_ev_covariance.restart import compare as original_compare
from part_ev_covariance_continuation import comparison as C
from part_ev_covariance_continuation.trace import saturation,threshold_difference

torch.set_num_threads(1)


def test_counter_failure_does_not_hide_later_weights_optimizer_rng_or_loader_errors():
    b=dict(state=dict(physical_train=dict(health=dict(projection_saturated=10))),model={'weight':torch.ones(2)},
        optimizer={'slow':[torch.ones(2)]},rng={'torch':torch.zeros(5,dtype=torch.uint8)},
        loader_generators={'train':torch.zeros(5,dtype=torch.uint8)})
    a=deepcopy(b);a['state']['physical_train']['health']['projection_saturated']=11
    a['model']['weight'][1]+=.1;a['optimizer']['slow'][0][0]+=1e-6
    a['rng']['torch'][0]=1;a['loader_generators']['train'][1]=1
    with pytest.raises(ValueError,match='projection_saturated'):original_compare(a,b)
    r=C.inspect(a,b,PARITY)
    assert len(r['differences'])==5 and not r['existing_rules_passed']
    assert r['first_difference'].endswith('projection_saturated')
    assert {'health_diagnostics','model_parameters_and_buffers','ranger_radam','rng','private_loaders'}<=set(r['groups'])
    assert any(d['existing_rule_passed'] and d['kind']=='tensor' for d in r['differences'])
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize('kind',('small_float','large_float','integer','array','array_dtype','dtype','shape','missing','length','type','nan'))
def test_inspection_matches_original_pass_fail_without_modifying_it(kind):
    b=dict(x=torch.ones(3),rng=np.arange(4,dtype=np.uint32),count=3,rows=[1,2]);a=deepcopy(b)
    if kind=='small_float':a['x'][0]+=1e-6
    elif kind=='large_float':a['x'][0]+=.1
    elif kind=='integer':a['count']+=1
    elif kind=='array':a['rng'][0]+=1
    elif kind=='array_dtype':a['rng']=a['rng'].astype(np.int64)
    elif kind=='dtype':a['x']=a['x'].double()
    elif kind=='shape':a['x']=a['x'][:2]
    elif kind=='missing':del a['rows']
    elif kind=='length':a['rows'].append(3)
    elif kind=='type':a['count']=3.
    elif kind=='nan':a['x'][0]=float('nan')
    failed=False
    try:original_compare(a,b)
    except ValueError:failed=True
    r=C.inspect(a,b,PARITY)
    assert r['existing_rules_passed'] is not failed
    json.dumps(r,allow_nan=False)


def test_exact_restore_stays_exact_even_for_tiny_float_change():
    a=torch.ones(2);b=a.clone();b[0]+=1e-6
    assert C.inspect(a,b,PARITY)['existing_rules_passed']
    assert not C.inspect(a,b,PARITY,exact=True)['existing_rules_passed']
    with pytest.raises(ValueError,match='Exact tensor'):original_compare(a,b,exact=True)


def test_actual_health_threshold_is_fp64_not_fp32():
    x=torch.tensor([.99],dtype=torch.float32)
    assert (x>.99).sum()==0
    assert saturation(x)['count']==1  # Existing moments cast x to FP64 first.


def test_crossings_report_exact_values_signs_counts_and_bounded_examples():
    x=torch.full((2,2,32),.99,dtype=torch.float32)
    b=torch.nextafter(x,torch.full_like(x,-float('inf')))
    row=lambda v:dict(projection=v,valid=torch.ones(2,2,dtype=torch.bool),projection_calls=1)
    r=threshold_difference(row(x),row(b))
    assert r['crossings']==128 and r['net_count_difference']==128
    assert len(r['examples'])==32 and r['examples_bounded'] and r['all_crossings_within_64_fp32_ulp']
    assert r['examples'][0]['actual']>.99>r['examples'][0]['reference']


def test_input_skip_scale_and_loss_all_checked_even_if_health_differs():
    b=[dict(attempt=4,input_sha256='a',skipped=0,scale=128.,lookahead=4,learning_rate=.001,loss=2.)]
    a=deepcopy(b);a[0].update(input_sha256='b',skipped=1,loss=3.)
    r=C.updates(a,b,PARITY)
    assert {v['key'] for v in r['differences']}=={'input_sha256','skipped','loss'} and not r['existing_rules_passed']
