from pathlib import Path
from datetime import timedelta
import pytest
import torch
from part_ev_axial_memory import proofs as V,policy as K
from part_ev_axial_memory.runtime import ExecutionContext
from part_ev_measurement_axial_sporc.context import context

@pytest.mark.parametrize('mode',['half','eager'])
def test_native_complete_codec_disk_restores_and_bounded_tail(tmp_path,mode):
    torch.set_num_threads(2);c=ExecutionContext(context(),mode);sizes=[]
    def publish(name,row):
        p=tmp_path/(name+'.pt');torch.save(row,p);sizes.append(p.stat().st_size);return str(p)
    result=V.continuation(c,torch.device('cpu'),0,1,publish=publish,load=lambda p:torch.load(p,weights_only=False))
    assert result['successful_updates']==28 and result['exact_immediate_restore'] and not result['actual_ROOT_loader']
    assert len(sizes)==6 and sum(sizes)<300*2**20
    for ref in result['immediate']:c.restart.compare(torch.load(ref,weights_only=False),torch.load(result['split'],weights_only=False),exact=True)
    model=c.model.build_model(trim=False);model.stages[0].tile_checkpointed=not model.stages[0].tile_checkpointed
    with pytest.raises(ValueError,match='mask'):c.restart.require(model,c.authority)

def distributed_worker(rank,uri,directory):
    import torch.distributed as dist
    torch.set_num_threads(2);dist.init_process_group('gloo',init_method=uri,rank=rank,world_size=2,timeout=timedelta(seconds=300))
    try:
        c=ExecutionContext(context(),'eager',request_sha256='a'*64);R=c.runtime;root=Path(directory)
        def publish(name,row):
            def save():
                p=root/(name+'.pt');torch.save(row,p);return str(p)
            return R.root_call(save,rank,2)
        proof=V.continuation(c,torch.device('cpu'),rank,2,publish=publish,load=lambda p:torch.load(p,weights_only=False))
        assert proof['successful_updates']==28 and len(proof['immediate'])==2
        raw=V.parity_case(context(),'eager',7,1770,torch.device('cpu'),rank=rank)
        assert V.validate_parity(raw,context())['passed']
    finally:dist.destroy_process_group()

@pytest.mark.skipif(not torch.distributed.is_gloo_available(),reason='Two-process CPU backend unavailable')
def test_eager_complete_states_and_gradients_on_two_real_ranks(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(distributed_worker,args=((tmp_path/'store').resolve().as_uri(),str(tmp_path)),nprocs=2,join=True)
