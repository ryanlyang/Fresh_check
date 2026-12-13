from copy import deepcopy
import pytest
import torch
from part_ev_relational_template import runtime as R,health as H,restart as S
from part_ev_relational_template.observations import collect,raw_capture,threshold
from part_ev_relational_template.engine import initial_state

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def observed():
    m,o,s=R.fresh('candidate',torch.device('cpu'),trim=False);xs,y=R.tensors(R.fixed_batch(4,3),torch.device('cpu'))
    return m,o,s,R.step(m,o,s,xs,y,0,audit=True,amp=False)['diagnostics']

def test_closed_health_and_exact_restore_include_every_field(observed):
    m,o,s,h=observed;H.validate(h)
    state=initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,last_health=h)
    packet=S.snapshot(m,o,s,state,{'probe':'exact_health'})
    actual=S.restore(packet,m,o,s,{'probe':'exact_health'})
    assert actual==state
    bad=deepcopy(packet);bad['state']['last_health']['population']['jets']+=1
    with pytest.raises(ValueError):S.compare(bad,packet,exact=True)

@pytest.mark.parametrize('fault',['row','target','population','inventory','missing','gradient','overflow','predicate','extra'])
def test_independent_health_never_waives_invalid_extrema(observed,fault):
    row=deepcopy(observed[3])
    if fault=='row':row['outer_0']['row_error']['maximum']=.01
    if fault=='target':row['outer_7']['target_error']['maximum']=.01
    if fault=='population':row['population']['singletons']=999999
    if fault=='inventory':row['inventory']['outer_updates']=7
    if fault=='missing':row.pop('outer_2')
    if fault=='gradient':row['gradients'].pop(next(n for n in row['gradients'] if n.startswith('mod.relational_template.')))
    if fault=='overflow':row['gradient_overflow']=True;row['skipped']=0
    if fault=='predicate':row['near_zero']['count']=row['near_zero']['population']+1
    if fault=='extra':row['untyped_exemption']=True
    with pytest.raises(ValueError):H.validate(row)

def test_observational_crossings_require_stored_value_witnesses(observed):
    original=deepcopy(observed[3]);actual=deepcopy(original)
    population=original['saturated']['population']
    raw_reference=torch.full((population,),.5,dtype=torch.float64);raw_reference[:2]=torch.tensor([.01,.99],dtype=torch.float64)
    raw_actual=raw_reference.clone();raw_actual[0]=.01-1e-12
    original['saturated']=dict(count=0,population=population,examples=[])
    actual['saturated']=dict(count=1,population=population,examples=[float(raw_actual[0])])
    with pytest.raises(ValueError,match='crossing'):H.compare_observations(actual,original)
    with H.comparison_raw({'saturated':raw_actual.numpy()},{'saturated':raw_reference.numpy()}):
        differences=H.compare_observations(actual,original)
    assert differences[0]['crossings'][0]['index']==0
    assert H.verify_recorded_pair(actual,original,dict(health_differences=[dict(actual=actual,reference=original,differences=differences)]))
    bad=deepcopy(differences);bad[0]['crossings'][0]['actual']=.5
    with pytest.raises(ValueError):H.compare_observations(actual,original,witnesses=bad)

def test_thresholds_use_stored_fp64_relations_without_rounding_to_fp32():
    values=torch.tensor([1e-10-1e-20,1e-10+1e-20],dtype=torch.float64)
    with collect() as row,raw_capture() as raw:threshold('near_zero',values,low=1e-10)
    assert row['near_zero']['count']==1 and raw['near_zero'].dtype.name=='float64'
