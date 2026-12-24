import torch
from part_ev_axial_speed.runtime import ExecutionContext
from part_ev_axial_speed import measure as M,worker as W
from part_ev_measurement_axial_sporc.context import context

def test_unprofiled_global512_steps_and_separate_profile_witness(tmp_path):
    torch.set_num_threads(2);c=ExecutionContext(context(),'stage_only','batched')
    result=M.timed(c,3,torch.device('cpu'),0,1,small=True)
    assert result['global_batch']==512 and result['steps']==2 and result['profiled'] is False
    assert result['actual_ROOT_loading'] is False and [r['attempt'] for r in result['history']]==[2,3]
    a=M.witness(c,3,torch.device('cpu'),0,1,small=True)
    b=M.witness(c,3,torch.device('cpu'),0,1,small=True,output=tmp_path,trace_path=tmp_path/'results/traces/trace.json')
    assert M.compare_witness(b,a,c)['passed']
    assert b['trace']['bytes']>0 and b['profile']['top_self_cpu']
    assert all('self_cpu_us' in row and 'inclusive_device_us' in row for row in b['profile']['scopes'])

def test_health_probe_exposes_actual_scalar_read_counts():
    result=W.health_probe(context(),torch.device('cpu'))
    assert result['passed'] and result['cases'][0]['legacy_scalar_reads']==595
    assert result['cases'][0]['batched_scalar_reads']==1
