from datetime import timedelta
from pathlib import Path
import torch
import pytest

def worker(rank,uri,directory):
    import torch.distributed as dist
    from part_ev_measurement_axial_sporc.context import context
    from part_ev_axial_speed import proofs as V,policy as K
    from part_ev_axial_speed.runtime import ExecutionContext
    torch.set_num_threads(2)
    dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=900))
    c=context();root=Path(directory)
    try:
        for mode,health in K.ARMS:
            x=ExecutionContext(c,mode,health,request_sha256='a'*64);R=x.runtime;tag=K.arm_name(mode,health)
            def save(name,row):
                path=root/(tag+'_'+name+'.pt')
                def publish():torch.save(row,path);return str(path)
                return R.root_call(publish,rank,2)
            result=V.continuation(x,torch.device('cpu'),rank,2,publish=save,
                load=lambda p:torch.load(p,weights_only=False))
            assert result['passed'] and result['successful_updates']==28
            assert result['actual_ROOT_loader'] is False and len(result['restored'])==2
        for mode in ('stage_only','tile_only'):
            raw=V.parity_case(c,mode,7,1770,torch.device('cpu'),rank=rank)
            assert V.validate_parity(raw,c)['passed']
    finally:dist.destroy_process_group()

@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Actual two-rank CPU backend unavailable')
def test_all_six_executions_on_real_two_rank_gloo(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(worker,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
