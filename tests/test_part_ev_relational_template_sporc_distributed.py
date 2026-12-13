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
