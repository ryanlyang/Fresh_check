"""Optional real two-A100/NCCL integration; never simulated hardware proof."""
from datetime import timedelta
import json
from pathlib import Path
import pytest
import torch
import torch.distributed as dist


def worker(rank,init,output):
    from part_ev_relational_template_sporc.context import Context
    from part_ev_relational_template_sporc import verification as V
    torch.cuda.set_device(rank);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    dist.init_process_group('nccl',rank=rank,world_size=2,init_method=Path(init).as_uri(),timeout=timedelta(minutes=5))
    try:
        ctx=Context();device=torch.device('cuda',rank)
        normalization=V.normalization(ctx,device,rank,2)
        gradients=V.gradients(ctx,device,rank,2)
        failures=V.failures(ctx,device,rank,2)
        base,model,opt,scaler,learning=V.learning(ctx,device,rank,2)
        continuation=V.continuation(ctx,base,model,opt,scaler,learning,device,rank,2,Path(output)/'restart')
        row=dict(normalization=normalization,gradients=gradients,failures=failures,learning=learning,continuation=continuation)
        (Path(output)/f'rank_{rank}.json').write_text(json.dumps(row),encoding='utf-8')
    finally:dist.destroy_process_group()


def has_two_a100s():
    return (dist.is_available() and dist.is_nccl_available() and torch.cuda.device_count()==2
        and all('A100' in torch.cuda.get_device_name(i) for i in (0,1)))


@pytest.mark.skipif(not has_two_a100s(),reason='Requires two actual A100s/NCCL; production benchmark gates remain pending')
def test_actual_two_a100_normalization_gradients_learning_overflow_restart(tmp_path):
    torch.multiprocessing.spawn(worker,args=(str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    for rank in (0,1):
        row=json.loads((tmp_path/f'rank_{rank}.json').read_text())
        assert row['normalization']['passed'] and row['gradients']['gradient_tensors']==309
        assert row['learning']['successful_updates']==16 and row['failures']['optimizer_exact']
        assert row['continuation']['updates']==12 and len(row['continuation']['trials'])==4


def activation_worker(rank,init,output):
    from part_ev_relational_template_sporc.context import Context
    from part_ev_relational_template_sporc import verification as V,benchmark as B
    torch.cuda.set_device(rank);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    dist.init_process_group('nccl',rank=rank,world_size=2,init_method=Path(init).as_uri(),timeout=timedelta(minutes=5))
    try:
        ctx=Context();R,S=ctx.runtime,ctx.restart;device=torch.device('cuda',rank)
        base,model,opt,scaler,learned=V.learning(ctx,device,rank,2)
        state=ctx.engine.initial_state();state.update(step=learned['attempts'],successful_updates=16,
            amp_skipped_steps=learned['attempts']-16,train_batches_consumed=learned['attempts'],
            exposure_train={'jets':20*learned['attempts']})
        R.seed_everything(101+rank);authority={'probe':'actual_A100_stress_activation_regression'}
        saved=S.snapshot(base,opt,scaler,state,authority,loader_generators={},world=2)
        V.activate(base);error=None
        try:S.snapshot(base,opt,scaler,state,authority,loader_generators={},world=2)
        except ValueError as exc:
            if 'Replicas disagree' not in str(exc):raise
            error=str(exc)
        if error is None:raise ValueError('Original rank-random fixture unexpectedly agreed')
        state=S.restore(saved,base,opt,scaler,authority,rank=rank,world=2,apply_rng=True)
        proof=B.activate_stress(ctx,base,opt,scaler,state,2)
        xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,2),device);successful=0
        for _ in range(50):
            row=R.step(base,model,opt,scaler,xs,y,state['step'],2)
            state['step']+=1;state['train_batches_consumed']+=1;state['amp_skipped_steps']+=row['skipped']
            state['successful_updates']=state['step']-state['amp_skipped_steps']
            state['exposure_train']['jets']+=row['exposure_counts']['jets'];successful+=1-row['skipped']
        if not successful:raise ValueError('No successful post-activation updates')
        after=S.snapshot(base,opt,scaler,state,authority,loader_generators={},world=2)
        S.restore(after,base,opt,scaler,authority,rank=rank,world=2,apply_rng=True)
        S.exact_loaded(after,base,opt,scaler,state,authority,{},2)
        result=dict(execution='actual_two_A100_NCCL',rank=rank,original_snapshot_error=error,
            activation=proof,post_activation_attempts=50,successful_updates=successful,
            exact_shared_snapshot=True,exact_restore=True,authorizes_training=False)
        (Path(output)/f'activation_rank_{rank}.json').write_text(json.dumps(result),encoding='utf-8')
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not has_two_a100s(),reason='Requires two actual A100s/NCCL; local CPU evidence is insufficient')
def test_actual_two_a100_stress_activation_preserves_replicas_rng_and_full_restart(tmp_path):
    torch.multiprocessing.spawn(activation_worker,args=(str(tmp_path/'activation_init'),str(tmp_path)),nprocs=2,join=True)
    for rank in (0,1):
        row=json.loads((tmp_path/f'activation_rank_{rank}.json').read_text())
        assert row['original_snapshot_error'] and row['activation']['rng_modes_scaler_exact']
        assert row['post_activation_attempts']==50 and row['successful_updates']>0
        assert row['exact_shared_snapshot'] and row['exact_restore'] and not row['authorizes_training']
