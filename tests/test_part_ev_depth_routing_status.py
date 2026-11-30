import json
import pytest
from part_ev_depth_routing import status as S,protocol as P

def test_epoch_comparisons_next_boundary_staleness_and_no_payload_reads(tmp_path,monkeypatch):
    monkeypatch.setattr(P,'run_directory',lambda output,arm:tmp_path/arm)
    for arm,accuracy in [('control',.86),('routing',.87)]:
        P.write(tmp_path/arm/'validation/check_01.json',dict(check=1,step=20000,accuracy=accuracy))
    (tmp_path/'logs').mkdir()
    row=dict(stage='training',task=P.task('routing'),step=25000,loss=1.)
    (tmp_path/'logs/evdr_sporc_train_routing_123.out').write_text(json.dumps(row)+'\n')
    result=S.display(tmp_path)
    assert result['common_cutoff']==1 and result['same_check_comparisons'][0]['delta_pp']==pytest.approx(1.)
    assert result['arms']['routing']['progress']['percent_to_boundary']==25.
    assert result['arms']['routing']['last_training_log']['log_age_seconds']>=0
    assert result['best_through_common_cutoff']['control']['accuracy']==.86
    P.write(tmp_path/'routing/training_complete.json',{'marker':True})
    assert S.display(tmp_path)['arms']['routing']['progress'] is None

def test_unknown_gpu_intent_never_reported_as_complete_gpu_hour_accounting(tmp_path,monkeypatch):
    P.write(tmp_path/'pipeline_submissions.json',[dict(status='unknown',phase='benchmark')])
    monkeypatch.setattr(S.subprocess,'check_output',lambda *a,**k:(_ for _ in ()).throw(AssertionError('no known job ID')))
    result=S.allocated_cost(tmp_path)
    assert result['gpu_hours'] is None and 'Unreconciled' in result['unavailable']
