from pathlib import Path
import torch
import pytest
from part_ev_axial_speed.runtime import ExecutionContext
from part_ev_axial_speed import proofs as V
from part_ev_measurement_axial_sporc.context import context

@pytest.mark.parametrize('mode',['stage_only','tile_only'])
def test_native_full_ranger_scaler_rng_private_stream_continuation(tmp_path,mode):
    torch.set_num_threads(2);c=ExecutionContext(context(),mode,'batched');saved={}
    def publish(name,row):
        p=tmp_path/(name+'.pt');torch.save(row,p);saved[name]=p;return name
    def load(name):return torch.load(saved[name],weights_only=False)
    result=V.continuation(c,torch.device('cpu'),0,1,publish=publish,load=load)
    assert result['passed'] and result['successful_updates']==28
    assert result['exact_immediate_restore'] and result['actual_ROOT_loader'] is False
    assert sum(r['skipped'] for r in result['tail_history'])>=1
    assert len(result['restored'])==2
    assert len(result['immediate'])==2
    for name in result['immediate']:c.restart.compare(load(name),load('split'),exact=True)
    split=load('split');final=load('restored')
    assert split['state']['successful_updates']==19 and final['state']['successful_updates']==28
    assert final['shared']['optimizer']['step_counter']==4
    assert final['rank_states'][0]['streams']['train']['consumed']==final['state']['step']
    objects=c.runtime.fresh('candidate',torch.device('cpu'),1,trim=False)
    objects[0].checkpointed=not objects[0].checkpointed
    with pytest.raises(ValueError,match='execution program'):
        c.restart.restore(split,objects[0],objects[2],objects[3],split['shared']['authority'],rank=0,world=1)

def test_independent_fp64_equations_and_all_parameter_derivatives():
    torch.set_num_threads(2);c=context();raw=V.independent_math(c)
    result=V.validate_math(raw,c)
    assert result['passed'] and result['comparisons']==605
