import copy
import json
from datetime import timedelta
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
from part_ev_modes import active_probe as A,verification as V
from part_ev_modes.config import PARITY,ACTIVE_PROBE_POLICY
from tests.test_part_ev_modes_protocol import evidence


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize('arm',['control','modes'])
def test_real_probe_all_named_gradients_and_exact_fixed_restores(arm,tmp_path):
    row=V.active_parity(arm,torch.device('cpu'),0,1,diagnostic_directory=tmp_path)
    raw=json.loads((tmp_path/'probe_rank_0.json').read_text())
    assert row['active_repeat']==raw and raw['passed']
    assert [t['name'] for t in raw['trials']]==A.POLICY['warmup']+A.POLICY['trials']
    assert set(raw['comparisons'])==set(A.POLICY['comparisons'])
    names=set(dict(V.R.build_model(arm).named_parameters()))
    for comparison in raw['comparisons'].values():
        assert set(comparison['gradients'])==names
        assert all(r['max_tolerance_ratio']<=1 for r in comparison['gradients'].values())
        assert all(r['rtol']==PARITY['gradient_rtol'] for r in comparison['gradients'].values())
    assert raw['policy']['optimizer_steps']==raw['policy']['retries']==0
    assert all(r['scaler_unchanged'] and r['optimizer_unchanged'] for r in raw['trials'])


def test_persistent_discrepancy_still_fails_and_records_all_comparisons(tmp_path,monkeypatch):
    original=V.OracleHead.forward
    def wrong(self,z):
        result=original(self,z);delta=torch.zeros_like(result);delta[:,0]=.1
        return result+delta
    monkeypatch.setattr(V.OracleHead,'forward',wrong)
    with pytest.raises(ValueError,match='active-repeat'):
        V.active_parity('modes',torch.device('cpu'),0,1,diagnostic_directory=tmp_path)
    raw=json.loads((tmp_path/'probe_rank_0.json').read_text())
    assert not raw['passed'] and raw['error']['stage']=='admission'
    assert set(raw['comparisons'])==set(A.POLICY['comparisons'])
    assert raw['largest_errors'][0]['max_tolerance_ratio']>1
    assert any('gradients.mod.' in item['path'] for item in raw['largest_errors'])


@pytest.mark.parametrize('owner,call',[('reference',2),('fast',3)])
def test_repeat_only_fault_is_not_hidden_by_warmup_or_retry(owner,call,tmp_path,monkeypatch):
    fresh=V.R.fresh;counts={}
    def wrapped(*a,**k):
        result=fresh(*a,**k)
        def fault(head,args,out):
            key='reference' if isinstance(head,V.OracleHead) else 'fast'
            counts[key]=counts.get(key,0)+1
            if key==owner and counts[key]==call:
                value=out.clone();value[:,0]+=.1;return value
        result[0].mod.fc.register_forward_hook(fault)
        return result
    monkeypatch.setattr(V.R,'fresh',wrapped)
    with pytest.raises(ValueError,match='active-repeat'):
        V.active_parity('modes',torch.device('cpu'),0,1,diagnostic_directory=tmp_path)
    assert counts=={'reference':3,'fast':3}
    raw=json.loads((tmp_path/'probe_rank_0.json').read_text())
    assert any(r['max_tolerance_ratio']>1 for r in raw['comparisons'][owner+'_repeat']['features'].values())


@pytest.mark.parametrize('change',[
    lambda r:r['trials'].pop(),lambda r:r['trials'][2].update(full_restore_exact=False),
    lambda r:r['trials'][0].update(scaler_unchanged=False),lambda r:r.update(rank=0),
    lambda r:r.update(world_size=1),lambda r:r.update(local_events=4),
    lambda r:r['comparisons'].pop('fast_repeat'),
    lambda r:r['comparisons']['reference_repeat'].update(rng_exact=False),
    lambda r:r['comparisons']['reference_vs_fast']['gradients'].clear(),
    lambda r:r['comparisons']['fast_repeat']['features']['loss'].update(max_tolerance_ratio=1.01),
    lambda r:r['comparisons']['reference_vs_fast_repeat']['features']['z'].update(atol=1.),
    lambda r:r['comparisons']['reference_vs_fast']['gradients']['mod.fc.x'].update(dtype='torch.float16'),
    lambda r:r['comparisons']['reference_vs_fast']['features']['logits'].update(shape=[4,10]),
    lambda r:r['policy'].update(retries=1),
])
def test_sporc_admission_cannot_waive_or_forge_rank_active_evidence(change):
    from part_ev_modes.evidence import validate
    spec,row,launch=evidence();raw=row['models'][1]['correctness'][1]['checks']['active_amp']['active_repeat']
    change(raw)
    with pytest.raises((ValueError,KeyError)):validate(spec,row,launch)


def active_worker(rank,init_path,output):
    """CPU/Gloo tests coordination only, not CUDA AMP or SyncBN arithmetic."""
    from part_ev_modes import runtime as R
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=Path(init_path).as_uri(),
        timeout=timedelta(seconds=45))
    original=R.fresh
    def fixture(arm,device,world,**kwargs):
        assert world==1 and kwargs.pop('training_world')==2
        return original(arm,device,1,**kwargs)
    R.fresh=fixture
    try:
        row=V.active_parity('modes',torch.device('cpu'),rank,2,diagnostic_directory=Path(output)/'good')
        assert row['active_repeat']['local_events']==2 and row['active_repeat']['rank']==rank
        def broken(arm,device,world,**kwargs):
            result=fixture(arm,device,world,**kwargs)
            if rank==0:result[0].mod.fc.register_forward_hook(lambda m,a,out:out*float('nan'))
            return result
        R.fresh=broken;rejected=False
        try:V.active_parity('modes',torch.device('cpu'),rank,2,diagnostic_directory=Path(output)/'bad')
        except RuntimeError:rejected=True
        assert rejected
        assert R.gather(rejected,2)==[True,True]
    finally:
        R.fresh=original;dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),reason='Gloo unavailable')
def test_real_two_process_probe_records_each_rank_and_coordinates_local_failure(tmp_path):
    torch.multiprocessing.spawn(active_worker,args=(str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    for rank in (0,1):
        good=json.loads((tmp_path/f'good/probe_rank_{rank}.json').read_text())
        bad=json.loads((tmp_path/f'bad/probe_rank_{rank}.json').read_text())
        assert good['passed'] and good['world_size']==2 and good['rank']==rank
        assert not bad['passed'] and bad['error']['stage']=='reference_warmup'


def test_active_policy_is_science_bound_but_training_and_numerical_recipe_are_unchanged(monkeypatch):
    from part_ev_modes.config import science_hash,SCIENCE,COUNTS,recipe
    from part_ev_depth_routing.config import PARITY as NATIVE_PARITY
    before=science_hash();science=copy.deepcopy(SCIENCE);counts=copy.deepcopy(COUNTS);schedule=recipe()
    assert PARITY==NATIVE_PARITY
    monkeypatch.setitem(ACTIVE_PROBE_POLICY,'global_events',8)
    assert science_hash()!=before and SCIENCE==science and COUNTS==counts and recipe()==schedule
