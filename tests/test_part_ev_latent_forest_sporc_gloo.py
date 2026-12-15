"""Real two-process CPU reduction; explicitly excludes training SyncBN/NCCL proof."""
from datetime import timedelta
import json
from pathlib import Path
import pytest
import torch
import torch.distributed as dist


def worker(rank,init,output):
    from part_ev_latent_forest_sporc.context import Context
    from part_ev_latent_forest_sporc import verification as V,precision as A
    from part_ev_latent_forest.model import build_model as native_model
    torch.set_num_threads(2)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=Path(init).as_uri(),timeout=timedelta(seconds=120))
    try:
        ctx=Context()
        # DDP forbids CPU SyncBatchNorm even in eval. This diagnostic-only
        # factory retains native BN; global-gradient comparison uses eval BN.
        # No result from this test is accepted as normalization/GPU evidence.
        ctx.model.build_model=lambda arm='candidate',**kw:native_model('forest' if arm=='candidate' else arm,**kw)
        proof=V.gradients(ctx,torch.device('cpu'),rank,2)
        R=ctx.runtime;base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),2,trim=False)
        V.activate(base);base.eval()
        buckets=A.bucket_inventory(model,2)
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,2),torch.device('cpu'))
        with A.audit_precision(base,expected_dtype=torch.float32,gradient_buckets=buckets) as trace:
            pred=model(*values)
            with A.backward_phase():torch.nn.functional.cross_entropy(pred.float(),y).backward()
        A.validate(trace,'torch.float32',candidate=True,backward=True)
        if len(set(R.gather(R.state_digest({n:p.grad for n,p in base.named_parameters()}),2)))!=1:
            raise ValueError('Actual Gloo reduced gradients disagree')
        def bad_io():
            if rank==0:raise OSError('coordinated_Gloo_fixture')
        try:R.all_call(bad_io,2)
        except RuntimeError as error:
            if 'coordinated_Gloo_fixture' not in str(error):raise
        else:raise ValueError('Rank-local failure was not coordinated')
        result=dict(execution='CPU_Gloo_native_BN_diagnostic_only',normalization_proof=False,authorizes_training=False,
            rank=rank,proof=proof,gradient_bucket_elements=sum(buckets),coordinated_io=True)
        (Path(output)/f'gloo_rank_{rank}.json').write_text(json.dumps(result),encoding='utf-8')
    finally:dist.destroy_process_group()


@pytest.mark.skipif(not(dist.is_available() and dist.is_gloo_available()),reason='CPU Gloo unavailable; does not replace mandatory A100/NCCL gate')
def test_two_actual_cpu_processes_full_forest_reduced_gradients_buckets_and_failure_coordination(tmp_path):
    try:dist.ProcessGroupGloo.create_device(hostname='127.0.0.1')
    except RuntimeError as error:
        if str(error)!='makeDeviceForHostname(): unsupported gloo device':raise
        pytest.skip('Installed local Gloo advertises availability but has no usable transport device; NCCL admission remains mandatory')
    torch.multiprocessing.spawn(worker,args=(str(tmp_path/'gloo_init'),str(tmp_path)),nprocs=2,join=True)
    for rank in (0,1):
        result=json.loads((tmp_path/f'gloo_rank_{rank}.json').read_text())
        assert result['proof']['gradient_tensors']==308 and len(result['proof']['active_parameters'])==308
        assert result['gradient_bucket_elements']==2383690 and result['coordinated_io']
        assert not result['normalization_proof'] and not result['authorizes_training']
