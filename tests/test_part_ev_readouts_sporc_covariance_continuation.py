"""CPU/synthetic trajectory health and unchanged hard failures, not GPU evidence."""
from copy import deepcopy
import json
import subprocess
import sys
import pytest
import torch
from part_ev_covariance.restart import compare as original_compare
from part_ev_readouts_sporc import covariance_continuation as C
from part_ev_readouts_sporc.config import configuration
from part_ev_readouts_sporc.context import Context
from tests._covariance_fixture import physical

torch.set_num_threads(1)


def payload():
    state=dict(step=6,validated_checks=0,successful_updates=6,train_batches_consumed=6,
        amp_skipped_steps=0,validation_batches_consumed=0,
        physical_train=dict(jets=3072,method='covariance',health=physical(3072)),
        physical_validation=dict(jets=0,method=None,health=None))
    shared=dict(state=deepcopy(state),model={'weight':torch.ones(3)},
        optimizer={'moment':torch.zeros(3),'step_counter':0},authority={'probe':'actual_sporc_root_model_v1'})
    ranks=[dict(rng={'torch':torch.zeros(5,dtype=torch.uint8)},scaler={'scale':128.},
                modes={'training':True},loader_generators={'train':torch.zeros(5,dtype=torch.uint8)}) for _ in range(2)]
    return dict(schema='part_ev_readouts_sporc_v1',method='covariance',world_size=2,
                state=state,shared=shared,rank_states=ranks)


def state_sync(row):
    row['shared']['state']=deepcopy(row['state'])
    return row


def trajectory(a,b,errors=None):
    return C.compare_trajectory(a,b,original_compare=original_compare,errors=errors)


def test_observations_differ_but_original_restore_remains_exact():
    reference=payload();actual=deepcopy(reference)
    h=actual['state']['physical_train']['health']
    h.update(projection_saturated=2,correction_max=.014753026887774467,trace_min=.4993,
             root_residual_max=2.059572324272573e-15)
    state_sync(actual);before=deepcopy(actual)
    proof=trajectory(actual,reference)
    assert C.validate_proof(proof)
    differences=proof['populations']['physical_train']['differences']
    assert set(differences)=={'projection_saturated','correction_max','trace_min','root_residual_max'}
    assert differences['projection_saturated']==dict(actual=2,reference=0)
    original_compare(actual,before,exact=True)
    with pytest.raises(ValueError,match='Exact scalar'):original_compare(actual,reference,exact=True)
    with pytest.raises(ValueError,match='Exact scalar'):original_compare(actual,reference)
    json.dumps(proof,allow_nan=False)


def test_actual_one_ulp_projection_crossing_is_not_serialization_failure():
    from part_ev_covariance.head import CovarianceHead
    from part_ev_covariance.observations import core_health
    torch.manual_seed(101);head=CovarianceHead(checkpointed=False).eval()
    x=.2*torch.randn(1,8,32);x[0,0,0]=torch.tensor(.99)
    y=x.clone();y[0,0,0]=torch.nextafter(y[0,0,0],torch.tensor(0.))
    health=[];outputs=[]
    for view in (x,y):
        with torch.no_grad(),core_health() as record:
            output,_=head.from_projected(view,torch.zeros(1,8),torch.zeros(1,128),torch.ones(1,8,dtype=torch.bool))
        health.append(record);outputs.append(output)
    assert (x-y).abs().max().item()==2**-24
    assert [h['projection_saturated'] for h in health]==[1,0]
    assert torch.equal(*outputs)  # Zero-initialized correction, not full-GPU parity.
    actual=dict(jets=1,method='covariance',health=health[0])
    reference=dict(jets=1,method='covariance',health=health[1])
    proof=C.population_pair(actual,reference)
    assert proof['differences']['projection_saturated']==dict(actual=1,reference=0)
    with pytest.raises(ValueError):original_compare(actual,reference,exact=True)


@pytest.mark.parametrize('fault',('root','coupled','nan','missing','extra','counter_bound','events','jets',
                                 'low_support','singletons','method','health_none','type'))
def test_bad_health_and_exact_population_fail_closed(fault):
    reference=payload();actual=deepcopy(reference);p=actual['state']['physical_train'];h=p['health']
    if fault=='root':h['root_residual_max']=1e-8
    elif fault=='coupled':h['coupled_residual_max']=1e-8
    elif fault=='nan':h['trace_min']=float('nan')
    elif fault=='missing':del h['root_residual_max']
    elif fault=='extra':h['unknown_health']=0
    elif fault=='counter_bound':h['projection_saturated']=3072*128*32+1
    elif fault=='events':h['events']+=1
    elif fault=='jets':p['jets']+=1;h['events']+=1
    elif fault=='low_support':h['low_support']+=1
    elif fault=='singletons':h['singletons']+=1
    elif fault=='method':p.update(method='origin',health=None)
    elif fault=='health_none':p['health']=None
    elif fault=='type':h['trace_min']=0
    state_sync(actual)
    with pytest.raises((ValueError,TypeError,KeyError)):trajectory(actual,reference)


@pytest.mark.parametrize('fault',('parameter','optimizer','nonfinite','step','schedule','rng','scaler','loader','mode',
                                 'inconsistent','outside_named_ledger','authority','schema','rank_coverage','dtype','shape'))
def test_all_training_state_keeps_original_rules(fault):
    reference=payload();actual=deepcopy(reference)
    if fault=='parameter':actual['shared']['model']['weight'][0]+=.1
    elif fault=='optimizer':actual['shared']['optimizer']['moment'][0]+=2.6e-5
    elif fault=='nonfinite':actual['shared']['optimizer']['moment'][0]=float('nan')
    elif fault=='step':actual['state']['step']+=1;state_sync(actual)
    elif fault=='schedule':actual['shared']['optimizer']['step_counter']=1
    elif fault=='rng':actual['rank_states'][0]['rng']['torch'][0]=1
    elif fault=='scaler':actual['rank_states'][0]['scaler']['scale']=64.
    elif fault=='loader':actual['rank_states'][0]['loader_generators']['train'][0]=1
    elif fault=='mode':actual['rank_states'][0]['modes']['training']=False
    elif fault=='inconsistent':actual['state']['physical_train']['health']['projection_saturated']+=1
    elif fault=='authority':actual['shared']['authority']['probe']='seven_update_full_state_v1'
    elif fault=='schema':actual['schema']='other'
    elif fault=='rank_coverage':actual['rank_states'].pop()
    elif fault=='dtype':actual['shared']['model']['weight']=actual['shared']['model']['weight'].double()
    elif fault=='shape':actual['shared']['model']['weight']=actual['shared']['model']['weight'][:2]
    else:
        for row,value in ((reference,0),(actual,1)):
            row['shared']['model']['health']={'projection_saturated':value}
    with pytest.raises(ValueError):trajectory(actual,reference)


def test_small_model_drift_uses_unchanged_bounds_and_reports_ratio():
    reference=payload();actual=deepcopy(reference);actual['shared']['model']['weight'][0]+=1e-6
    errors={};proof=trajectory(actual,reference,errors)
    assert 0<errors['max_error']<1e-4 and 0<errors['max_tolerance_ratio']<=1
    assert C.validate_proof(proof)
    with pytest.raises(ValueError):original_compare(actual,reference,exact=True)


@pytest.mark.parametrize('fault',('policy','world','attempts','validation','missing','differences','population','nan'))
def test_admission_reconstructs_raw_health_not_boolean_claims(fault):
    proof=trajectory(payload(),payload())
    if fault=='policy':proof['policy']['version']='invented'
    elif fault=='world':proof['world_size']=1
    elif fault=='attempts':proof['attempted_updates']=3
    elif fault=='validation':proof['validation_checks']=1
    elif fault=='missing':del proof['populations']['physical_validation']
    elif fault=='differences':proof['populations']['physical_train']['differences']['trace_min']={'actual':0.,'reference':1.}
    elif fault=='population':
        for key in ('actual','reference'):
            p=proof['populations']['physical_train'][key];p['jets']-=1;p['health']['events']-=1
    else:proof['populations']['physical_train']['actual']['health']['root_residual_max']=float('nan')
    with pytest.raises((ValueError,KeyError,TypeError)):C.validate_proof(proof)


def test_policy_is_covariance_sporc_only_and_binds_new_science():
    from part_ev_fullscale.protocol import digest
    for method in ('origin','radiation','covariance'):
        cfg=configuration(method)
        assert cfg.PARITY==cfg.source.PARITY
        assert ('continuation_comparison' in cfg.POLICY)==(method=='covariance')
        assert ('continuation_comparison' in cfg.SCIENCE)==(method=='covariance')
        assert hasattr(Context(method).restart,'compare_trajectory')==(method=='covariance')
        assert 'continuation_comparison' not in cfg.source.POLICY
        if method=='covariance':
            science=deepcopy(cfg.SCIENCE);policy=deepcopy(cfg.POLICY)
            del science['continuation_comparison'];del policy['continuation_comparison']
            old=digest(dict(schema=cfg.SCHEMA,science=science,recipe=cfg.recipe(),resources=cfg.RESOURCES,
                            policy=policy,parity=cfg.source.PARITY))
            assert old!=cfg.science_hash()


def test_admission_helper_is_torch_free():
    proof=trajectory(payload(),payload())
    code='import sys,json; from part_ev_readouts_sporc.covariance_continuation import validate_proof; validate_proof(json.loads(sys.argv[1])); assert "torch" not in sys.modules'
    result=subprocess.run([sys.executable,'-B','-c',code,json.dumps(proof)],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
