"""Fixed warmup cannot widen bounds, leak state, hide faults, or retry."""
import copy
import json
import pytest
import torch
from part_ev_modes import verification as V
from part_ev_modes.config import IDENTITY_PROBE_POLICY,PARITY,SCIENCE,COUNTS,recipe,science_hash
from part_ev_modes.identity_probe import validate_probe
from part_ev_modes.restart import compare
from tests.test_part_ev_modes_protocol import evidence


@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def install_feature_fault(monkeypatch,*,owner,call):
    fresh=V.R.fresh;calls={'native':0,'modes':0};models={}
    def wrapped(arm,*args,**kwargs):
        result=fresh(arm,*args,**kwargs);base=result[0];key='native' if arm=='control' else 'modes'
        models[key]=base
        def fault(module,args,out):
            calls[key]+=1
            if key==owner and calls[key]==call:return out+1e-4
        base.mod.blocks[-1].register_forward_hook(fault)
        return result
    monkeypatch.setattr(V.R,'fresh',wrapped)
    return calls,models


def test_cold_difference_is_retained_but_exact_restoration_and_warmed_repeats_gate(monkeypatch):
    calls,models=install_feature_fault(monkeypatch,owner='native',call=1)
    row=V.initial_identity(torch.device('cpu'),0,1);probe=row['identity_probe']
    assert probe['cold_features']['H8']['max_tolerance_ratio']>1
    assert calls=={'native':3,'modes':3}  # one fixed warmup, exactly two measurements
    assert probe['policy']==IDENTITY_PROBE_POLICY and probe['optimizer_steps']==probe['retries']==0
    assert probe['post_warmup_restore']=={n:dict(full_state_exact=True,rank_rng_exact=True,gradients_cleared=True)
        for n in calls}
    assert [t['name'] for t in probe['trials']]==['native_a','modes_a','native_b','modes_b']
    for comparison in probe['comparisons'].values():
        assert comparison['rng_exact']
        assert all(e['max_tolerance_ratio']<=1 for e in comparison['features'].values())
        assert all(e['max_tolerance_ratio']<=1 for e in comparison['gradients'].values())
    for base in models.values():
        # The installed native trimmer stops incrementing after its fifth call.
        assert base.mod.trimmer._counter==5
        assert not base.mod.fc._forward_pre_hooks
        assert len(base.mod.blocks[-1]._forward_hooks)==1  # only our external fault hook remains
    json.dumps(row,allow_nan=False)


@pytest.mark.parametrize('owner,call',[('native',2),('native',3),('modes',2),('modes',3)])
def test_warmed_feature_fault_fails_without_retrying(owner,call,monkeypatch):
    calls,_=install_feature_fault(monkeypatch,owner=owner,call=call)
    with pytest.raises((AssertionError,ValueError)):
        V.initial_identity(torch.device('cpu'),0,1)
    assert calls=={'native':3,'modes':3}


@pytest.mark.parametrize('fault',['rng','buffer','trimmer','gradients'])
def test_immediate_restoration_is_still_exact_including_bn(fault,monkeypatch):
    if fault=='gradients':
        monkeypatch.setattr(torch.nn.Module,'zero_grad',lambda *a,**k:None)
    else:
        original=V.restore_rank_state
        def bad_restore(base,rng):
            if fault=='rng':return  # second owner's warmup cannot reuse advanced RNG
            original(base,rng)
            if fault=='buffer':
                bn=next(m for m in base.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
                bn.running_mean[0]+=1.862645149230957e-9
            else:base.mod.trimmer._counter+=1
        monkeypatch.setattr(V,'restore_rank_state',bad_restore)
    with pytest.raises(ValueError):V.initial_identity(torch.device('cpu'),0,1)


def test_warmup_parameter_mutation_is_caught_before_it_can_be_restored_away(monkeypatch):
    original=V.R.fresh
    def fresh(arm,*args,**kwargs):
        result=original(arm,*args,**kwargs)
        def mutate(module,args,out):
            with torch.no_grad():next(module.parameters()).data.add_(1e-4)
        if arm=='control':result[0].register_forward_hook(mutate)
        return result
    monkeypatch.setattr(V.R,'fresh',fresh)
    with pytest.raises(ValueError,match='Exact tensor changed'):
        V.initial_identity(torch.device('cpu'),0,1)


def test_no_optimizer_step_or_tolerance_change_and_native_control_identity_stays_scoped(monkeypatch):
    from part_ev_fullscale.optimizer import Ranger
    from part_ev_modes.config import SCOPED_NATIVE,IDENTITY_POLICY
    from part_ev_fullscale.protocol import digest
    frozen=copy.deepcopy(PARITY)
    def step(*a,**k):raise AssertionError('A disposable identity warmup must not optimize')
    monkeypatch.setattr(Ranger,'step',step)
    V.initial_identity(torch.device('cpu'),0,1)
    assert PARITY==frozen
    previous=digest(dict(science=SCIENCE,counts=COUNTS,recipe=recipe(),parity=PARITY,identity_policy=IDENTITY_POLICY))
    assert science_hash()!=previous
    assert 'part_ev_modes/verification.py' not in SCOPED_NATIVE and 'part_ev_modes/identity_probe.py' not in SCOPED_NATIVE


@pytest.mark.parametrize('amp',[False,True])
def test_actual_raw_evidence_matches_prepared_shared_inventory_and_two_rank_shapes(monkeypatch,amp):
    # Run the genuine model locally on four events, matching each A100 rank's
    # fixture shape. This exercises serialization/admission, NOT CUDA/SyncBN.
    split=V.R.split_batch
    monkeypatch.setattr(V.R,'split_batch',lambda batch,rank,world:split(batch,rank,2))
    row=V.initial_identity(torch.device('cpu'),0,1,amp=amp)
    spec=dict(identity_inventory=row['post_forward_state']['inventory'],identity_probe_policy=IDENTITY_PROBE_POLICY)
    validate_probe(json.loads(json.dumps(row['identity_probe'])),spec,amp=amp)


@pytest.fixture
def admission():
    spec,row,_=evidence()
    return spec,row['models'][1]['correctness'][0]['checks']['initial_amp_identity']['identity_probe']


@pytest.mark.parametrize('mutate',[
    lambda r:r.update(retries=1),lambda r:r.update(optimizer_steps=1),
    lambda r:r.update(local_events=8),lambda r:r['warmup'].pop(),
    lambda r:r['warmup'][0].update(forward_backward_calls=2),
    lambda r:r['warmup'][0].update(parameters_unchanged=False),
    lambda r:r['warmup'][1].update(full_state_restore_exact=False),
    lambda r:r['post_warmup_restore']['native'].update(rank_rng_exact=False),
    lambda r:r['trials'][2].update(gradients_cleared=False),
    lambda r:r['trials'][3]['native_pipeline'].update(particle_7=2),
    lambda r:r['comparisons'].pop('native_repeat'),
    lambda r:r['comparisons'].pop('modes_repeat'),
    lambda r:r['comparisons']['native_vs_modes']['features']['H8'].update(max_abs_error=1e-6,max_tolerance_ratio=1.01,exact=False),
    lambda r:r['comparisons']['native_repeat']['features']['z'].update(max_abs_error=1e-6,max_tolerance_ratio=1.01,exact=False),
    lambda r:r['comparisons']['modes_repeat']['gradients']['weight'].update(max_abs_error=1e-5,max_tolerance_ratio=1.01,exact=False),
    lambda r:r['comparisons']['native_vs_modes_repeat'].update(rng_exact=False),
    lambda r:r['comparisons']['native_vs_modes']['gradients'].clear(),
    lambda r:r['comparisons']['native_repeat']['features']['H8'].update(max_abs_error=float('nan')),
    lambda r:r['policy'].update(retries=99),
])
def test_admission_requires_all_restores_fixed_counts_and_unchanged_bounds(admission,mutate):
    spec,row=admission;mutate(row)
    with pytest.raises((ValueError,KeyError)):validate_probe(row,spec,amp=True)


def test_admission_treats_only_cold_features_as_descriptive_and_validates_all_measured_features(admission):
    spec,row=admission
    row['cold_features']['H8'].update(max_abs_error=4.35e-6,max_tolerance_ratio=2.69,exact=False)
    validate_probe(row,spec,amp=True)
    row['comparisons']['native_vs_modes']['features']['H8'].update(row['cold_features']['H8'])
    with pytest.raises(ValueError,match='unchanged feature/gradient bound'):validate_probe(row,spec,amp=True)
