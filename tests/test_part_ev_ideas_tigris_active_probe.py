import copy
import json
import pytest
import torch
from part_ev_ideas_tigris.context import Context
from part_ev_ideas_tigris import active_probe as A
from tests.test_part_ev_ideas_tigris_protocol import evidence


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_real_modes_probe_records_every_named_gradient_and_fixed_trials(tmp_path):
    ctx=Context('modes');proof=ctx.verification.active_parity('candidate',torch.device('cpu'),0,1,diagnostic_directory=tmp_path)
    raw=json.loads((tmp_path/'probe.json').read_text());assert raw==proof['active_repeat']
    assert raw['passed'] and [r['name'] for r in raw['trials']]==A.POLICY['warmup']+A.POLICY['trials']
    assert all(r['gradients_cleared'] and r['parameters_unchanged'] and r['inputs_unchanged'] for r in raw['trials'])
    names=set(raw['comparisons']['reference_vs_fast']['gradients'])
    assert len(names)==proof['gradients'] and 'mod.fc.prototypes' in names
    assert set(raw['comparisons'])==set(A.POLICY['comparisons'])
    from part_ev_state_compare.identity import state_inventory
    native=ctx.model.build_model('control')
    shared=state_inventory(native,{n for n in native.state_dict() if not n.startswith('mod.fc.')})
    candidate=ctx.model.build_model('candidate')
    A.validate(ctx,raw,dict(identity_inventory=shared,model_inventories={'candidate':ctx.model.inventory(candidate)}),'candidate',amp=False)
    for entry in raw['comparisons']['reference_vs_fast']['gradients'].values():
        assert entry['max_tolerance_ratio']<=1 and len(entry['worst_index'])==len(entry['shape'])
        assert entry['rtol']==ctx.config.PARITY['gradient_rtol']


def test_real_discrepancy_still_fails_and_saves_all_comparisons(tmp_path,monkeypatch):
    ctx=Context('modes');cls=ctx.local_verification.OracleHead;original=cls.forward
    def wrong(self,z):
        result=original(self,z);delta=torch.zeros_like(result);delta[:,0]=.1;return result+delta
    monkeypatch.setattr(cls,'forward',wrong)
    with pytest.raises(ValueError,match='active-repeat'):ctx.verification.active_parity('candidate',torch.device('cpu'),0,1,diagnostic_directory=tmp_path)
    raw=json.loads((tmp_path/'probe.json').read_text())
    assert raw['passed'] is False and raw['error']['stage']=='admission'
    assert set(raw['comparisons'])==set(A.POLICY['comparisons']) and raw['largest_errors']
    assert raw['largest_errors'][0]['max_tolerance_ratio']>1
    assert any(r['mismatched_elements']>0 for r in raw['comparisons']['reference_vs_fast']['gradients'].values())


@pytest.mark.parametrize('change',[
    lambda r:r['trials'].pop(),lambda r:r['trials'][2].update(full_restore_exact=False),
    lambda r:r['comparisons'].pop('fast_repeat'),
    lambda r:r['comparisons']['reference_repeat'].update(rng_exact=False),
    lambda r:r['comparisons']['reference_vs_fast']['gradients'].clear(),
    lambda r:r['comparisons']['fast_repeat']['features']['loss'].update(max_tolerance_ratio=1.01),
    lambda r:r['comparisons']['reference_vs_fast_repeat']['features']['z'].update(atol=1.),
])
def test_raw_admission_does_not_waive_embedded_active_proof(change):
    ctx,spec,row,launch=evidence('modes')
    # The independent whole-model FP32 gate remains strict. Candidate AMP now
    # uses separately tested v2 component/bridge evidence, not this old layout.
    proof=row['models'][1]['correctness'][0]['checks']['active_fp32']['active_repeat'];change(proof)
    with pytest.raises((ValueError,KeyError)):ctx.evidence.validate(spec,row,launch)


def test_routing_does_not_gain_modes_probe_or_change_original_numerical_bounds():
    from part_ev_modes.config import PARITY
    routing=Context('routing');modes=Context('modes')
    assert 'active_probe' not in routing.config.SCIENCE
    assert modes.config.SCIENCE['active_probe']==A.POLICY
    assert modes.config.PARITY==PARITY and A.POLICY['optimizer_steps']==A.POLICY['retries']==0
