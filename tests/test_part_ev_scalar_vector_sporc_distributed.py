"""Actual CPU/Gloo logic; no synthetic A100 environment or GPU admission proof."""
from datetime import timedelta
import json
from pathlib import Path
import pytest
import torch
import torch.distributed as dist

def worker(rank,init,output):
    from part_ev_scalar_vector_sporc.context import Context
    from part_ev_scalar_vector_sporc import verification as V
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=Path(init).as_uri(),timeout=timedelta(minutes=5))
    try:
        ctx=Context();device=torch.device('cpu')
        gradients=V.gradients(ctx,device,rank,2)
        failures=V.failures(ctx,device,rank,2)
        original_fresh=ctx.runtime.fresh
        def enabled_cpu_scaler(*args,**kwargs):
            base,model,opt,_=original_fresh(*args,**kwargs)
            return base,model,opt,torch.amp.GradScaler('cpu',enabled=True)
        ctx.runtime.fresh=enabled_cpu_scaler
        base,model,opt,scaler,learning=V.learning(ctx,device,rank,2)
        original_step=ctx.runtime.step
        def after_split_overflow(*args,**kwargs):
            # The real runtime injects only on rank zero after reduction; the
            # healthy peer must make the same native scaler/optimizer decision.
            kwargs['inject_overflow']=args[6]==learning['attempts']+3
            return original_step(*args,**kwargs)
        ctx.runtime.step=after_split_overflow
        continuation=V.continuation(ctx,base,model,opt,scaler,learning,device,rank,2,Path(output)/'restart')
        row=dict(device='actual_cpu_gloo_not_A100_proof',gradients=gradients,failures=failures,
            learning=learning,continuation=continuation)
        (Path(output)/f'rank_{rank}.json').write_text(json.dumps(row),encoding='utf-8')
    finally:dist.destroy_process_group()

@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),reason='CPU Gloo unavailable')
def test_actual_two_rank_full_model_gradients_learning_overflow_and_restart(tmp_path):
    try:dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')
    except RuntimeError as error:
        if 'unsupported gloo device' in str(error):pytest.skip('Installed CPU wheel advertises Gloo but has no usable transport; actual A100/NCCL gates remain mandatory')
        raise
    torch.multiprocessing.spawn(worker,args=(str(tmp_path/'init'),str(tmp_path)),nprocs=2,join=True)
    records=[]
    for rank in (0,1):
        row=json.loads((tmp_path/f'rank_{rank}.json').read_text())
        records.append(row)
        assert row['gradients']['gradient_tensors']==277 and row['learning']['successful_updates']==16
        assert row['failures']['optimizer_exact'] and row['continuation']['updates']==12
        assert len(row['continuation']['trials'])==4 and row['continuation']['full_state']
        assert all(t['attempts']==13 and t['skips']==1 for t in row['continuation']['trials'])
    from part_ev_scalar_vector_sporc.restart_packets import local_binding
    from part_ev_scalar_vector_sporc.restart_evidence import validate
    assert validate([r['continuation'] for r in records],tmp_path/'restart',local_binding(2,True),[r['learning'] for r in records])
