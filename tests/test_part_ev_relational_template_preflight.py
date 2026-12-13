import os
import pytest
import torch
from part_ev_relational_template import protocol as P,runtime as R,verification as V,restart as S
from part_ev_relational_template.config import PLATFORM,COUNTS

torch.set_num_threads(2)

def test_actual_local_import_and_constructor_preflight_reads_no_dataset(monkeypatch):
    import part_ev_fullscale.data as data
    monkeypatch.setattr(data,'inspect_dataset',lambda *a,**k:pytest.fail('Import/constructor preflight must precede data scans'))
    row=P.runtime_environment()
    assert {a:r['parameters'] for a,r in row['constructor_compatibility'].items()}==COUNTS
    assert row==P.runtime_environment()

def test_preparation_rejects_environment_before_costly_data_scan(tmp_path,monkeypatch):
    import part_ev_fullscale.data as data
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:{})
    monkeypatch.setattr(P,'check_storage',lambda *a,**k:None)
    monkeypatch.setattr(data,'inspect_dataset',lambda *a,**k:pytest.fail('Unsupported environment reached data scan'))
    def fail():raise ValueError('unsupported constructor/source/import')
    monkeypatch.setattr(P,'runtime_environment',fail)
    with pytest.raises(ValueError,match='unsupported'):P.prepare(tmp_path)

def test_local_actual_profiler_sees_all_declared_forward_backward_and_recompute_scopes():
    from part_ev_relational_template.diagnostics import profile
    from part_ev_relational_template.config import PROFILE_SCOPES
    row=profile(torch.device('cpu'))
    assert set(row['stages'])==PROFILE_SCOPES and all(r['calls']>0 for r in row['stages'].values())
    assert row['visible_forward_backward_flops']>0 and row['excluded_operations']

@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count()==1 and 'GH200' in torch.cuda.get_device_name()),
    reason='Actual allocated Tigris GH200 is required; CPU tests do not discharge S3')
def test_actual_allocated_gh200_amp_and_full_state_numerical_probes(tmp_path):
    if not os.environ.get('SLURM_JOB_ID'):pytest.skip('An authorized GH200 allocation is required')
    device,_=R.setup(dict(resources=PLATFORM))
    assert V.identity(device,amp=True)['passed']
    assert V.active(device,amp=True)['passed']
    m,o,s,learned=V.learning(device)
    assert S.probe(m,o,s,device,tmp_path,learning=learned)['passed']
