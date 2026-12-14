"""Actual retained native kinematics/backward; CPU is not A100 AMP admission."""
from copy import deepcopy
import pytest
import torch
from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
from part_ev_relational_template import benchmark as B, runtime as R
from part_ev_relational_template_sporc.context import Context

torch.set_num_threads(2)


def small(kind):
    raw=B.stress_batch(kind)
    return ({k:v[:6].clone() for k,v in raw[0].items()},
            {'_label_':raw[1]['_label_'][:6].clone()}, {})


def native_pairs(vectors):
    return pairwise_lv_fts(vectors[:,:,:,None],vectors[:,:,None,:])


def test_seam_fixture_retains_zero_soft_and_hard_timelike_vectors():
    values=B.stress_batch('seam_tails')[0]
    v=values['pf_vectors'];original=R.fixed_batch(512,128)[0]['pf_vectors']
    assert v.shape==(512,4,128) and torch.isfinite(v).all()
    assert torch.count_nonzero(v[::3])==0
    torch.testing.assert_close(v[1::3,3],torch.logspace(-12,6,128)[None].expand(171,-1))
    torch.testing.assert_close(v[1::3,:3]/v[1::3,3:4],original[1::3,:3]/original[1::3,3:4])
    assert (v[:,3].square()>=v[:,:3].square().sum(1)).all()
    assert torch.equal(v[2::3],original[2::3])
    assert values['pf_mask'].all() and values['pf_features'][:,16].min()<torch.pi<values['pf_features'][:,16].max()
    assert values['pf_features'][:,[11,13]].abs().max()==1
    assert native_pairs(v[:6]).isfinite().all()


@pytest.mark.parametrize('kind',('seam_tails','mixed_multiplicity','slack_extreme','near_symmetric'))
def test_all_positive_cases_complete_actual_full_length_ce_backward_ranger(kind):
    ctx=Context();runtime=ctx.runtime;device=torch.device('cpu')
    base,model,opt,scaler=runtime.fresh('candidate',device,1,trim=False)
    ctx.verification.activate(base)
    if kind=='slack_extreme':
        with torch.no_grad():
            head=base.mod.relational_template
            head.delta_score.bias.fill_(100);head.target_logits[:,0]=100;head.target_logits[:,1:]=-100
    raw=small(kind);xs,y=runtime.tensors(raw,device)
    assert xs[2].shape==(6,4,128) and native_pairs(xs[2]).isfinite().all()
    if kind=='mixed_multiplicity':assert set(xs[3].sum(-1).flatten().tolist())=={1,2,17,65,97,128}
    before={n:p.detach().clone() for n,p in base.named_parameters()}
    row=runtime.step(base,model,opt,scaler,xs,y,0,1,amp=False)
    assert row['skipped']==0 and torch.isfinite(torch.tensor(row['loss']))
    assert opt.step_counter==1 and any(not torch.equal(p,before[n]) for n,p in base.named_parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in base.parameters())
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in base.mod.relational_template.parameters())
    assert runtime.finite_state(opt.state_dict())
    ctx.model.assert_clear(base)


@pytest.mark.parametrize('fault',('zero_energy_nonzero_momentum','unrepresentable_energy_tail'))
def test_original_bad_four_vectors_still_fail_before_backward_or_optimizer(fault):
    ctx=Context();runtime=ctx.runtime;device=torch.device('cpu')
    base,model,opt,scaler=runtime.fresh('candidate',device,1,trim=False)
    raw=R.fixed_batch(6,128);v=raw[0]['pf_vectors']
    if fault=='zero_energy_nonzero_momentum':v[::3,3]=0
    else:v[1::3,3]=torch.logspace(-12,30,128)
    # All public numbers are finite, but native rapidity/pair masses are not.
    assert v.isfinite().all() and not native_pairs(v).isfinite().all()
    before={n:p.detach().clone() for n,p in base.named_parameters()}
    optimizer=deepcopy(opt.state_dict());scale=deepcopy(scaler.state_dict())
    xs,y=runtime.tensors(raw,device)
    with pytest.raises(RuntimeError,match='Invalid processed detector views'):
        runtime.step(base,model,opt,scaler,xs,y,0,1,amp=False)
    assert all(p.grad is None for p in base.parameters())
    # Training-mode BatchNorm buffers may already have seen the bad forward;
    # rejection promises no backward/update, not rollback of disposable buffers.
    assert all(torch.equal(p,before[n]) for n,p in base.named_parameters()) and opt.step_counter==0
    ctx.restart.compare(opt.state_dict(),optimizer,exact=True)
    ctx.restart.compare(scaler.state_dict(),scale,exact=True)
    ctx.model.assert_clear(base)
