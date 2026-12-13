"""Real full-model CPU derivatives; local arithmetic is not A100/NCCL proof."""
from copy import deepcopy
import pytest
import torch
from part_ev_particle_field_sporc.context import Context
from part_ev_particle_field_sporc import verification as V,evidence as E,model as M
from part_ev_particle_field_sporc.config import DDP_GRADIENT_CASES,POLICY
from part_ev_gpu_scaling.benchmark import fixed_batch,split_batch
from part_ev_screen.data import batch_fingerprint
from part_ev_particle_field.verification import comparison

torch.set_num_threads(2)


@pytest.mark.parametrize('n',[3,7])
def test_fixture_changes_only_angles_and_consumes_no_global_rng(n):
    before=torch.get_rng_state().clone()
    original=fixed_batch(8,n);zero=V.gradient_fixture(n,'zero_angles');angular=V.gradient_fixture(n,'distinct_angles')
    assert torch.equal(before,torch.get_rng_state())
    assert batch_fingerprint(original)==batch_fingerprint(zero)
    assert not bool(angular[0]['pf_points'].eq(0).all())
    assert torch.unique(angular[0]['pf_points'][0].T,dim=0).shape[0]==n
    for key in ('pf_features','pf_vectors','pf_mask'):assert torch.equal(original[0][key],angular[0][key])
    assert torch.equal(original[1]['_label_'],angular[1]['_label_'])
    assert POLICY['ddp_gradient_fixtures']==[dict(geometry=g,particles=n) for g,n in DDP_GRADIENT_CASES]


@pytest.fixture(scope='module')
def local_proof():
    ctx=Context();proof=V.gradients(ctx,torch.device('cpu'),0,1)
    return proof,M.inventory(ctx.model.build_model())


def test_real_zero_angle_blind_spot_and_full_distinct_angle_coverage(local_proof):
    proof,inventory=local_proof;names={p['name'] for p in inventory}
    zero=set().union(*(set(c['active_parameters']) for c in proof['cases'] if c['geometry']=='zero_angles'))
    angular=set().union(*(set(c['active_parameters']) for c in proof['cases'] if c['geometry']=='distinct_angles'))
    assert names-zero=={f'blocks.{i}.field.theta_I' for i in range(12)}
    assert angular==set(proof['active_parameters'])==names and len(names)==227
    assert proof['world_size']==1  # Real local derivatives, not a simulated DDP verdict.
    assert [(c['geometry'],c['n']) for c in proof['cases']]==list(DDP_GRADIENT_CASES)
    for c in proof['cases']:
        assert set(c['gradients'])==names
        assert c['value']['rtol']==2e-5 and c['value']['atol']==2e-6
        assert all(g['rtol']==2e-4 and g['atol']==2e-5 for g in c['gradients'].values())


def test_two_disjoint_shard_ce_derivative_average_matches_global_reference():
    # Execute each shard serially to test arithmetic without fabricating a
    # process group. The actual NCCL reduction remains a remote admission gate.
    ctx=Context();device=torch.device('cpu');base=ctx.model.build_model(trim=False).eval()
    reference=ctx.model.build_model(trim=False,checkpointed=False).eval();reference.load_state_dict(base.state_dict())
    for geometry,n in DDP_GRADIENT_CASES:
        raw=V.gradient_fixture(n,geometry);xs,y=ctx.runtime.tensors(raw,device)
        reference.zero_grad(set_to_none=True)
        expected=reference(*xs);torch.nn.functional.cross_entropy(expected.float(),y).backward()
        base.zero_grad(set_to_none=True);parts=[]
        for rank in (0,1):
            local,truth=ctx.runtime.tensors(split_batch(raw,rank,2),device)
            observed=base(*local);parts.append(observed.detach())
            (torch.nn.functional.cross_entropy(observed.float(),truth)/2).backward()
        comparison(torch.cat(parts),expected,2e-5,2e-6)
        for (name,p),(other,q) in zip(base.named_parameters(),reference.named_parameters()):
            assert name==other and p.grad is not None and q.grad is not None
            comparison(p.grad,q.grad,2e-4,2e-5)


def controller_rows(local_proof):
    """Labelled metadata envelope for pure reducer tests, not GPU evidence."""
    proof,inventory=local_proof;rows=[]
    for rank in (0,1):
        row=deepcopy(proof);row.update(rank=rank,world_size=2,rank_multiplicities=[1,1 if rank==0 else 9,17])
        for c in row['cases']:c['local_input_sha256']=batch_fingerprint(split_batch(V.gradient_fixture(c['n'],c['geometry']),rank,2))
        rows.append(row)
    return rows,dict(model_inventories=dict(candidate=inventory))


def test_controller_reconstructs_fixture_hashes_and_activity_unions(local_proof):
    rows,spec=controller_rows(local_proof);E.validate_gradients(rows,spec)
    # Direct local proof cannot satisfy the two-rank validator.
    with pytest.raises(ValueError):E.validate_gradients([local_proof[0]],spec)


@pytest.mark.parametrize('fault',['missing_geometry','wrong_global_input','wrong_rank_input','missing_derivative',
    'inactive_imaginary','forged_union','claimed_only_in_zero_case','duplicate_activity','looser_tolerance'])
def test_forged_or_incomplete_gradient_evidence_still_blocks(local_proof,fault):
    rows,spec=controller_rows(local_proof);row=rows[0]
    imaginary='blocks.0.field.theta_I'
    if fault=='missing_geometry':row['cases']=row['cases'][:2]
    if fault=='wrong_global_input':row['cases'][2]['global_input_sha256']=row['cases'][0]['global_input_sha256']
    if fault=='wrong_rank_input':row['cases'][2]['local_input_sha256']='f'*64
    if fault=='missing_derivative':row['cases'][2]['gradients'].pop(imaginary)
    if fault in ('inactive_imaginary','claimed_only_in_zero_case'):
        for c in row['cases']:
            if c['geometry']=='distinct_angles':c['active_parameters'].remove(imaginary)
        if fault=='claimed_only_in_zero_case':row['cases'][0]['active_parameters']=sorted(row['cases'][0]['active_parameters']+[imaginary])
    if fault=='forged_union':row['active_parameters'].remove(imaginary)
    if fault=='duplicate_activity':row['cases'][2]['active_parameters'].append(imaginary)
    if fault=='looser_tolerance':row['cases'][2]['gradients'][imaginary]['atol']=.001
    with pytest.raises(ValueError):E.validate_gradients(rows,spec)


def test_all_zero_fixtures_cannot_pass_by_claiming_a_distinct_angle_label(monkeypatch):
    original=V.gradient_fixture
    monkeypatch.setattr(V,'gradient_fixture',lambda n,geometry:original(n,'zero_angles'))
    with pytest.raises(ValueError,match='missing_with_distinct_angles') as error:
        V.gradients(Context(),torch.device('cpu'),0,1)
    assert 'blocks.0.field.theta_I' in str(error.value)
