"""Non-admitting controller branch fixtures with real CPU health observations."""
from copy import deepcopy
import pytest
import torch
from part_ev_scalar_vector import evidence as E,runtime as R,model as M
from part_ev_scalar_vector import restart_packets,restart_evidence

torch.set_num_threads(2)


class AfterContinuationHealth(Exception):
    """Deliberately terminate before later checks; this fixture cannot admit."""


class StopAtExecution(dict):
    def __getitem__(self,key):
        if key=='checkpoint_rng_exact':raise AfterContinuationHealth()
        return super().__getitem__(key)


@pytest.fixture(scope='module')
def health():
    model,opt,scaler=R.fresh('candidate',torch.device('cpu'),trim=False)
    values,labels=R.tensors(R.fixed_batch(2,3),torch.device('cpu'))
    row=R.step(model,opt,scaler,values,labels,0,amp=False,audit=True)
    return row['diagnostics'],M.inventory(model)


def branch_fixture(monkeypatch,health):
    # Preceding hardware/raw-proof validators are isolated, not declared passed
    # on CPU. Synthetic bookkeeping only reaches the real continuation-health
    # comparison. A mandatory terminal sentinel prevents a positive admission.
    observations,inventory=health;names={p['name'] for p in inventory}
    monkeypatch.setattr(E,'validate_math',lambda *a,**kw:None)
    monkeypatch.setattr(E,'precision',lambda *a,**kw:None)
    monkeypatch.setattr(E.A,'binding',lambda *a,**kw:{'fixture':'non-admitting branch test'})
    monkeypatch.setattr(E.A,'validate_active',lambda *a,**kw:None)
    monkeypatch.setattr(restart_packets,'binding',lambda *a,**kw:{'fixture':'non-admitting branch test'})
    monkeypatch.setattr(restart_evidence,'validate',lambda *a,**kw:None)
    def witness(rtol,atol,elements):
        return dict(actual=0.,reference=0.,maximum_error=0.,maximum_tolerance_ratio=0.,rtol=rtol,atol=atol,elements=elements)
    checks={key:dict(passed=True,fixture='synthetic_controller_only_not_GPU_evidence') for key in E.CHECKS}
    checks['active_fp32'].update(execution='gh200',gradient_tensors=277,parameters=2472074,amp=False,
        gradients={p['name']:witness(2e-4,2e-5,p['parameters']) for p in inventory},
        value=witness(2e-5,2e-6,20),active_parameters=sorted(names),cases=[dict(n=3),dict(n=7)])
    history=[dict(attempt=i+1,loss=2.5-i*.01,skipped=0,scale=65536.,growth_tracker=i+1,
        learning_rate=.001,gradient_norm=1.,lookahead=(i+1)%6,diagnostics=observations,precision={}) for i in range(16)]
    losses=[r['loss'] for r in history]
    checks['learning'].update(execution='gh200',successful_updates=16,attempts=16,history=history,
        initial_scale=65536.,initial_lookahead=0,active_parameters=sorted(names),changed_parameters=sorted(names),
        initial_loss_mean=sum(losses[:4])/4,final_loss_mean=sum(losses[-4:])/4)
    checks['stream_replay'].update(real_root_stream=True,splits={split:dict(next_input_sha256='a'*64,
        reference_input_sha256='a'*64,private_generator_exact=True,batch=512,workers=2) for split in ('train','val')},
        model_continuation=dict(full_state=True,exact_restore=True,first_input_sha256='b'*64,
            reference_input_sha256='b'*64,max_tolerance_ratio=0.,validation_boundary=True,validation_batches=1,
            validation_input_sha256='c'*64,reference_validation_input_sha256='c'*64,health_compared=True,
            actual_health=deepcopy(observations),reference_health=deepcopy(observations)))
    checks['execution']=StopAtExecution(passed=True,fixture='terminal_non_admitting_sentinel')
    return checks,dict(model_inventories={'candidate':inventory},amp_gradient_fixtures=[])


@pytest.mark.parametrize('different_extrema',[False,True])
def test_real_root_continuation_health_branch_resolves_and_keeps_existing_policy(monkeypatch,health,different_extrema):
    checks,spec=branch_fixture(monkeypatch,health)
    if different_extrema:
        record=checks['stream_replay']['model_continuation']['reference_health']['contractions']['signed']
        record['minimum']+=.001;record['maximum']+=.001
    with pytest.raises(AfterContinuationHealth):
        E.validate_checks(checks,spec,gpu={'cuda_rng_state_bytes':1})


@pytest.mark.parametrize('fault',['population','gradient_inventory','coverage','nonfinite','head_bound'])
def test_continuation_health_gate_still_rejects_invalid_records(monkeypatch,health,fault):
    checks,spec=branch_fixture(monkeypatch,health)
    reference=checks['stream_replay']['model_continuation']['reference_health']
    if fault=='population':reference['events']+=1
    elif fault=='gradient_inventory':
        key=next(iter(reference['gradients']));reference['gradients']['forged_name']=reference['gradients'].pop(key)
    elif fault=='coverage':reference['normalization']['scalar_gain']['count']+=1
    elif fault=='nonfinite':reference['normalization']['scalar_denominator']['maximum']=float('nan')
    else:reference['head_norms']['scalar']['maximum']=17.
    with pytest.raises(ValueError):E.validate_checks(checks,spec,gpu={'cuda_rng_state_bytes':1})
