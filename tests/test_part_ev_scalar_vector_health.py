from copy import deepcopy
import pytest
import torch
from part_ev_scalar_vector import runtime as R,health as H,restart as S
from part_ev_scalar_vector.engine import initial_state

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def observed():
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    xs,y=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    return R.step(model,opt,scaler,xs,y,0,audit=True)['diagnostics']


def test_health_has_complete_finite_groups_and_all_route_gradients(observed):
    H.validate(observed);assert len(observed['gradients'])==277
    assert observed['events']==2 and observed['valid_particles']==6


def test_recomputed_observations_are_validated_but_immediate_restore_stays_exact(observed):
    changed=deepcopy(observed);changed['updates']['ffn_scalar']['maximum']+=.01
    errors={};S.compare({'last_health':changed},{'last_health':observed},errors=errors)
    assert errors['health_differences'][0]['actual']==changed
    with pytest.raises(ValueError):S.compare({'last_health':changed},{'last_health':observed},exact=True)
    for kind in ('bound','count','schema','gradient','rng','tensor','negative','gradient_elements'):
        changed=deepcopy(observed)
        if kind=='bound':changed['attention']['logit_abs']['maximum']=100.
        if kind=='count':changed['attention']['row_residual']['count']+=1
        if kind=='schema':changed['ffn'].pop('gate')
        if kind=='gradient':changed['gradients'].pop(next(iter(changed['gradients'])))
        if kind=='negative':changed['updates']['ffn_scalar']['minimum']=-1.
        if kind=='gradient_elements':changed['gradients'][next(iter(changed['gradients']))]['elements']+=1
        actual={'last_health':changed,'rng':1,'parameter':torch.tensor([1.])}
        reference={'last_health':observed,'rng':1,'parameter':torch.tensor([1.])}
        if kind=='rng':actual['rng']=2
        if kind=='tensor':actual['parameter']+=.01
        with pytest.raises((ValueError,KeyError)):S.compare(actual,reference)


def test_missing_lr_position_or_malformed_radam_cache_blocks_restoration():
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    row=S.snapshot(model,opt,scaler,initial_state(),{'probe':'negative_state'})
    for kind in ('lr','cache'):
        bad=deepcopy(row);group=bad['optimizer']['inner']['param_groups'][0]
        if kind=='lr':group['lr']=.01
        else:group['buffer'][0]=[1,float('nan'),1.]
        with pytest.raises(ValueError):S.validate_payload(bad,model,{'probe':'negative_state'})


def test_actual_gradient_overflow_has_flags_and_null_magnitude():
    model,opt,_=R.fresh('candidate',torch.device('cpu'),trim=False)
    scaler=torch.amp.GradScaler('cpu',enabled=True);xs,y=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    R.step(model,opt,scaler,xs,y,0,amp=False)
    row=R.step(model,opt,scaler,xs,y,1,amp=False,audit=True,inject_overflow=True)
    assert row['skipped']==1 and row['gradient_norm'] is None
    health=row['diagnostics'];H.validate(health)
    assert health['gradient_overflow'] and any(not r['finite'] and r['norm'] is None for r in health['gradients'].values())
