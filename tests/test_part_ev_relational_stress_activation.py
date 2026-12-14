"""Real local models/Ranger; independent CPU replicas are not A100/DDP proof."""
from copy import deepcopy
import pytest
import torch
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_relational_template_sporc.context import Context
from part_ev_relational_template_sporc import benchmark as B

torch.set_num_threads(2)


def populated(arm='candidate'):
    ctx=Context();R=ctx.runtime;device=torch.device('cpu')
    base,model,opt,scaler=R.fresh(arm,device,1,trim=False)
    xs,y=R.tensors(R.fixed_batch(4,3),device)
    row=R.step(base,model,opt,scaler,xs,y,0,1,amp=False)
    assert row['skipped']==0
    state=ctx.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,
        exposure_train={'jets':4})
    return ctx,base,opt,scaler,state


def test_original_activation_alone_breaks_sixteen_candidate_parameter_tensors():
    ctx=Context();R=ctx.runtime
    replicas=[ctx.model.build_model(trim=False) for _ in range(2)]
    assert R.state_digest(replicas[0].state_dict())==R.state_digest(replicas[1].state_dict())
    for rank,base in enumerate(replicas):
        R.seed_everything(101+rank);ctx.verification.activate(base)
    changed=[n for n,p in replicas[0].named_parameters() if not torch.equal(p,dict(replicas[1].named_parameters())[n])]
    assert len(changed)==16
    assert sum('.state.output' in n for n in changed)==8
    assert sum(n.startswith('mod.relational_template.') for n in changed)==8


@pytest.mark.parametrize('arm,count',[('control',8),('candidate',16)])
def test_isolated_activation_matches_replicas_and_preserves_complete_private_and_ranger_state(arm,count):
    ctx,base,opt,scaler,state=populated(arm);R,S=ctx.runtime,ctx.restart
    original_model=deepcopy(base.state_dict());original_opt=deepcopy(opt.state_dict());models=[]
    for rank in range(2):
        base.load_state_dict(original_model);opt.load_state_dict(original_opt)
        R.seed_everything(101+rank);torch.rand(3+rank*11)
        rng=capture_rank_state(base);scale=deepcopy(scaler.state_dict());counters=deepcopy(state)
        row=B.activate_stress(ctx,base,opt,scaler,state,1)
        S.compare(capture_rank_state(base),rng,exact=True)
        S.compare(opt.state_dict(),original_opt,exact=True);S.compare(scaler.state_dict(),scale,exact=True)
        assert state==counters and len(row['changed'])==count and row['seed']==101
        assert row['optimizer_exact'] and row['rng_modes_scaler_exact'] and row['disposable_only']
        models.append(deepcopy(base.state_dict()))
        assert row['model_after_sha256']==R.state_digest(models[-1])
    S.compare(models[0],models[1],exact=True)


@pytest.mark.parametrize('fault',['model','optimizer','canonical_counter'])
def test_existing_replica_disagreement_is_rejected_before_activation(monkeypatch,fault):
    ctx,base,opt,scaler,state=populated();R,S=ctx.runtime,ctx.restart
    auth=dict(probe='relational_sporc_stress_activation_v1',seed=101)
    other=S.snapshot(base,opt,scaler,state,auth,loader_generators={},world=1)['shared']
    if fault=='model':next(iter(other['model'].values())).add_(1)
    elif fault=='optimizer':other['optimizer']['slow'][0].add_(1)
    else:other['state']['step']+=1
    other_sha=R.state_digest(other);rng=capture_rank_state(base)
    monkeypatch.setattr(R,'gather',lambda value,world:[value,other_sha])
    monkeypatch.setattr(ctx.verification,'activate',lambda *_:pytest.fail('Preexisting disagreement cannot be overwritten'))
    with pytest.raises(ValueError,match='Replicas disagree'):B.activate_stress(ctx,base,opt,scaler,state,2)
    S.compare(capture_rank_state(base),rng,exact=True)


def test_post_activation_replica_disagreement_still_fails_the_exact_gate(monkeypatch):
    ctx,base,opt,scaler,state=populated();R,S=ctx.runtime,ctx.restart
    rng=capture_rank_state(base);calls=0
    def gather(value,world):
        nonlocal calls
        if isinstance(value,str):
            calls+=1
            return [value,'0'*64] if calls==2 else [value,value]
        return [value,deepcopy(value)]
    monkeypatch.setattr(R,'gather',gather)
    with pytest.raises(ValueError,match='Replicas disagree'):B.activate_stress(ctx,base,opt,scaler,state,2)
    S.compare(capture_rank_state(base),rng,exact=True)


def test_activation_exception_restores_rng_and_leaves_ranger_untouched(monkeypatch):
    ctx,base,opt,scaler,state=populated();S=ctx.restart
    rng=capture_rank_state(base);original_opt=deepcopy(opt.state_dict())
    def failed(_):
        torch.rand(23)
        raise RuntimeError('Injected disposable fixture failure')
    monkeypatch.setattr(ctx.verification,'activate',failed)
    with pytest.raises(RuntimeError,match='Injected disposable'):B.activate_stress(ctx,base,opt,scaler,state,1)
    S.compare(capture_rank_state(base),rng,exact=True);S.compare(opt.state_dict(),original_opt,exact=True)


def test_fixed_activation_survives_fifty_local_averaged_gradient_updates():
    # Explicit CPU average of two genuine gradients, not a simulated NCCL claim.
    # Fifty small-input updates cross eight Lookahead boundaries, reproducing
    # the stress interval that precedes the failed snapshot in job 22227071.
    ctx,first,opt0,scaler0,state=populated();R,S=ctx.runtime,ctx.restart
    second,_,opt1,scaler1=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    second.load_state_dict(first.state_dict());opt1.load_state_dict(deepcopy(opt0.state_dict()))
    replicas=(first,second);optimizers=(opt0,opt1);scalers=(scaler0,scaler1);rngs=[]
    for rank,(base,opt,scaler) in enumerate(zip(replicas,optimizers,scalers)):
        R.seed_everything(101+rank);B.activate_stress(ctx,base,opt,scaler,state,1)
        rngs.append(torch.get_rng_state())
    xs,y=R.tensors(R.fixed_batch(4,3),torch.device('cpu'))
    for attempt in range(50):
        for rank,(base,opt) in enumerate(zip(replicas,optimizers)):
            torch.set_rng_state(rngs[rank]);base.train();opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(base(*xs).float(),y).backward()
            rngs[rank]=torch.get_rng_state()
        for a,b in zip(first.parameters(),second.parameters()):
            assert a.grad is not None and b.grad is not None
            mean=(a.grad+b.grad)*.5;a.grad.copy_(mean);b.grad.copy_(mean)
        for opt in optimizers:opt.step()
    S.compare(first.state_dict(),second.state_dict(),exact=True)
    S.compare(opt0.state_dict(),opt1.state_dict(),exact=True)
    assert opt0.step_counter==opt1.step_counter==51%6
    assert all(v['step']==51 for v in opt0.state_dict()['inner']['state'].values())
