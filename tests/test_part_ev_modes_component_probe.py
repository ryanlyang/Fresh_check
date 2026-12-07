"""Orthogonal AMP verification: explicit role change, unchanged numeric bounds."""
import json
from datetime import timedelta
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
from part_ev_modes import component_probe as C,verification as V
from part_ev_modes.config import ACTIVE_PROBE_POLICY as POLICY,PARITY
from tests.test_part_ev_modes_protocol import evidence


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def candidate(row,rank=1):return row['models'][1]['correctness'][rank]['checks']['active_amp']['active_repeat']


def out_of_bounds(error):
    # A self-consistent finite witness at exactly twice the unchanged atol.
    error.update(max_abs_error=2*error['atol'],max_tolerance_ratio=2.,mismatched_elements=1,
        actual_at_worst=2*error['atol'],expected_at_worst=0.)


def legacy_disagreement(raw):
    c=raw['fixtures'][0]['legacy_combined']['combined_original'][0]
    out_of_bounds(c['gradients']['weight']);c['within_old_gradient_bounds']=False
    raw.update(legacy_gradients_within_old_bounds=False,legacy_gradient_max_tolerance_ratio=2.)


def test_complete_synthetic_evidence_admits_but_never_claims_old_amp_gate_passed():
    from part_ev_modes.evidence import validate
    spec,row,launch=evidence();legacy_disagreement(candidate(row))
    summary=validate(spec,row,launch);v=summary['models'][1]['amp_verification']
    assert summary['passed'] and not summary['authorizes_training']
    assert summary['warnings'] and 'not passed' in summary['warnings'][0]
    assert v==dict(policy_version=POLICY['version'],causal_backward_bridge_verified=True,
        full_amp_oracle_gradient_admission=False,legacy_gradients_within_old_bounds=False,legacy_gradient_max_tolerance_ratio=2.)
    assert summary['models'][0]['arm']=='control' and 'amp_verification' not in summary['models'][0]


@pytest.mark.parametrize('change',[
    lambda r:r.update(kind='old'),lambda r:r.update(passed=False),lambda r:r.update(rank=0),
    lambda r:r.update(world_size=1),lambda r:r['policy'].update(revision='silent'),
    lambda r:r['fixtures'].pop(),lambda r:r['fixtures'][0].update(particles=65),
    lambda r:r['fixtures'][0]['trials'].pop(),
    lambda r:r['fixtures'][0]['trials'][0].update(full_restore_exact=False),
    lambda r:r['fixtures'][0]['trials'][0].update(rng_restore_exact=False),
    lambda r:r['fixtures'][0]['trials'][0].update(scaler_unchanged=False),
    lambda r:r['fixtures'][0]['trials'][0].update(optimizer_unchanged=False),
    lambda r:r['fixtures'][0]['sources']['D_a'].update(z_sha256='d'*64),
    lambda r:r['fixtures'][0]['sources']['A_a'].update(all_gradients_nonzero=False),
    lambda r:r['fixtures'][0]['sources']['D_b'].update(prototype_rows_active=False),
    lambda r:r['fixtures'][0]['heads'].pop('fp64'),
    lambda r:r['fixtures'][0]['heads']['incoming']['comparisons']['a']['gradients'].pop('z'),
    lambda r:r['fixtures'][0]['heads']['fp32']['comparisons']['a']['gradients']['z'].update(rtol=.01),
    lambda r:r['fixtures'][0]['head_source_links'].pop('oracle_b'),
    lambda r:r['fixtures'][0]['checkpoint'].pop('oracle'),
    lambda r:r['fixtures'][0]['checkpoint']['production'][0]['gradients'].pop('weight'),
    lambda r:out_of_bounds(r['fixtures'][0]['checkpoint']['production'][0]['gradients']['weight']),
    lambda r:out_of_bounds(r['fixtures'][1]['repeats']['A']['gradients']['weight']),
    lambda r:out_of_bounds(r['fixtures'][0]['heads']['fp64']['comparisons']['a']['gradients']['mod.fc.raw_scale']),
    lambda r:out_of_bounds(r['fixtures'][0]['head_source_links']['oracle_a']['gradients']['z']),
    lambda r:r['fixtures'][0]['bridge']['trials'].pop(),
    lambda r:r['fixtures'][0]['bridge']['signals']['D_a_A'].update(sha256='d'*64),
    lambda r:r['fixtures'][0]['bridge']['signals']['D_a_B'].update(exact_injected=False),
    lambda r:r['fixtures'][0]['bridge']['signals']['D_b_A'].update(exact_retained=False),
    lambda r:r['fixtures'][0]['bridge']['source_matches'].pop('D_b_B'),
    lambda r:out_of_bounds(r['fixtures'][0]['bridge']['source_matches']['A_a_A']['gradients']['weight']),
    lambda r:out_of_bounds(r['fixtures'][1]['bridge']['checkpoint_pairs']['D_b']['gradients']['weight']),
    lambda r:r['fixtures'][0]['bridge']['residuals'].pop('b_B'),
    lambda r:out_of_bounds(r['fixtures'][1]['bridge']['residuals']['a_B']['gradients']['weight']),
    lambda r:r['fixtures'][0]['checkpoint']['production'][0]['post_forward_state'].update(exact_keys=[]),
    lambda r:r['fixtures'][0]['legacy_combined'].pop('head_checkpointed'),
    lambda r:r['fixtures'][0]['legacy_combined']['combined_original'][0].update(gradient_role='passed'),
    lambda r:r['fixtures'][0]['legacy_combined']['combined_original'][0]['gradients'].clear(),
    lambda r:r['fixtures'][0]['legacy_combined']['combined_original'][0]['gradients']['weight'].update(max_tolerance_ratio=float('nan')),
    lambda r:r['fixtures'][0]['legacy_combined']['combined_original'][0]['gradients']['weight'].update(dtype='torch.float16'),
    lambda r:r['fixtures'][0]['legacy_combined']['combined_original'][0]['gradients']['weight'].update(elements=1),
    lambda r:r['fixtures'][0]['legacy_combined']['combined_original'][0]['gradients']['weight'].update(max_tolerance_ratio=2.),
    lambda r:r.update(legacy_gradients_within_old_bounds=False),
    lambda r:r.update(legacy_gradient_max_tolerance_ratio=10.),
])
def test_missing_unexplained_or_forged_component_evidence_never_admits(change):
    from part_ev_modes.evidence import validate
    spec,row,launch=evidence();change(candidate(row))
    with pytest.raises((ValueError,KeyError)):validate(spec,row,launch)


def test_failed_old_gradients_cannot_be_hidden_or_waived():
    from part_ev_modes.evidence import validate
    spec,row,launch=evidence();raw=candidate(row);legacy_disagreement(raw)
    raw['fixtures'][0]['legacy_combined']['combined_original'][0]['within_old_gradient_bounds']=True
    with pytest.raises(ValueError,match='honest_legacy'):validate(spec,row,launch)


@pytest.mark.parametrize('value',[True,None])
def test_outer_admission_cannot_misrepresent_full_amp_independent_gradient_role(value):
    from part_ev_modes.evidence import validate
    spec,row,launch=evidence()
    row['models'][1]['correctness'][1]['checks']['active_amp']['full_amp_oracle_gradient_admission']=value
    with pytest.raises(ValueError,match='explicit orthogonal'):validate(spec,row,launch)


def test_real_cpu_component_collection_both_lengths_and_backward_bridges(tmp_path):
    # CPU exercises restored control flow and head math, not actual CUDA AMP.
    row=V.active_parity('modes',torch.device('cpu'),0,1,amp=True,diagnostic_directory=tmp_path)
    raw=json.loads((tmp_path/'probe_rank_0.json').read_text())
    assert row['active_repeat']==raw and raw['passed'] and row['verification_kind']==C.KIND
    assert (tmp_path/'probe_rank_0.json').stat().st_size<64*2**20
    assert [f['particles'] for f in raw['fixtures']]==[3,65]
    for f in raw['fixtures']:
        assert len({s['z_sha256'] for s in f['sources'].values()})==1
        assert set(f['heads'])=={'incoming','fp32','fp64'}
        assert len(f['bridge']['source_matches'])==8 and len(f['bridge']['residuals'])==4
        assert all(s['exact_injected'] and s['exact_retained'] for s in f['bridge']['signals'].values())
        for c in f['bridge']['residuals'].values():
            assert all(e['max_tolerance_ratio']<=1 for e in c['gradients'].values())
    assert row['full_amp_oracle_gradient_admission'] is False


def test_real_wrong_oracle_is_not_excused_by_legacy_diagnostic_role(tmp_path,monkeypatch):
    monkeypatch.setitem(POLICY['modes_amp'],'particles',[3])
    original=V.OracleHead.forward
    def wrong(self,z):
        result=original(self,z);delta=torch.zeros_like(result);delta[:,0]=.1
        return result+delta
    monkeypatch.setattr(V.OracleHead,'forward',wrong)
    with pytest.raises(ValueError,match='AMP component admission'):
        V.active_parity('modes',torch.device('cpu'),0,1,amp=True,diagnostic_directory=tmp_path)
    raw=json.loads((tmp_path/'probe_rank_0.json').read_text())
    assert not raw['passed'] and raw['error']['stage']=='admission'
    assert raw['fixtures'][0]['legacy_combined']['combined_original'][0]['features']['logits']['max_tolerance_ratio']>1


def test_checkpoint_fault_still_blocks_real_collector_and_cleans_up(tmp_path,monkeypatch):
    from part_ev_state_speed.model import FastStateMessage
    monkeypatch.setitem(POLICY['modes_amp'],'particles',[3])
    original=FastStateMessage.forward;fresh=V.R.fresh;owners=[]
    def factory(*args,**kwargs):
        result=fresh(*args,**kwargs);owners.append(result[0]);return result
    def wrong(self,*args,**kwargs):
        value=original(self,*args,**kwargs)
        return value if self.training else value+.1
    monkeypatch.setattr(V.R,'fresh',factory)
    monkeypatch.setattr(FastStateMessage,'forward',wrong)
    with pytest.raises(RuntimeError,match='Exact tensor changed'):
        V.active_parity('modes',torch.device('cpu'),0,1,amp=True,diagnostic_directory=tmp_path)
    raw=json.loads((tmp_path/'probe_rank_0.json').read_text())
    assert not raw['passed'] and 'Exact tensor changed' in raw['error']['message']
    assert all(p.grad is None for p in owners[0].parameters())
    assert not owners[0].mod.fc._forward_pre_hooks


def component_worker(rank,init_path,output):
    """Gloo coordination only; actual benchmark still demands two A100/SyncBN."""
    from part_ev_modes import runtime as R
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=Path(init_path).as_uri(),timeout=timedelta(seconds=90))
    original=R.fresh;POLICY['modes_amp']['particles']=[3]
    def fixture(arm,device,world,**kwargs):
        assert world==1 and kwargs.pop('training_world')==2
        return original(arm,device,1,**kwargs)
    R.fresh=fixture
    try:
        good=V.active_parity('modes',torch.device('cpu'),rank,2,amp=True,diagnostic_directory=Path(output)/'good')
        assert good['active_repeat']['rank']==rank
        # Fail during local evidence construction, between successive SyncBN
        # trials. Both ranks must exit together, not enter different collectives.
        original_compare=C.error
        def broken(*a,**k):
            if rank==0:raise ValueError('injected rank-local evidence error')
            return original_compare(*a,**k)
        C.error=broken;rejected=False
        try:V.active_parity('modes',torch.device('cpu'),rank,2,amp=True,diagnostic_directory=Path(output)/'bad')
        except RuntimeError:rejected=True
        assert R.gather(rejected,2)==[True,True]
    finally:
        R.fresh=original;dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),reason='Gloo unavailable')
def test_two_process_component_admission_coordinates_rank_local_failure(tmp_path):
    torch.multiprocessing.spawn(component_worker,args=(str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    for rank in (0,1):
        assert json.loads((tmp_path/f'good/probe_rank_{rank}.json').read_text())['passed']
        failed=json.loads((tmp_path/f'bad/probe_rank_{rank}.json').read_text())
        assert not failed['passed'] and 'injected rank-local' in failed['error']['message']


def test_other_scientific_identities_and_explicit_tigris_verification_revision():
    from part_ev_ideas_tigris.context import Context
    from part_ev_ideas_sporc.context import Context as Sporc
    # Tigris modes deliberately gained its own v2 verification policy after its
    # independent GH200 failure. Its model/math still come from unchanged SCIENCE.
    from part_ev_modes.config import SCIENCE
    assert Context('modes').config.SCIENCE['source']==SCIENCE
    assert Context('modes').config.SCIENCE['active_probe']['version']=='tigris_modes_active_orthogonal_v2'
    expected={'routing':'953510437ba2c02f0a532961c6a0704d3c89c5ec0be324cf80409360b5f75f2e'}
    for method,digest in expected.items():assert Context(method).config.science_hash()==digest
    for method,digest in dict(hypothesis='ee3899ead966d726ed2580d69c396196d3371df96910cbe1da49750055ede9ca',
            transport='ece3fa5539beb5a67372071a18d2e9cfcdee47f7ccc0f10eda981660812bc2f1',
            decay='2f3e1e4101a28c0bbb58b5b6b31519b57b9489d42d80edd8468efa3966c95b01').items():
        assert Sporc(method).config.science_hash()==digest
    assert POLICY['optimizer_steps']==0 and POLICY['retries']==0 and not POLICY['production_warmup']
    assert PARITY['amp_gradient_rtol']==.01 and PARITY['amp_gradient_atol']==.001
