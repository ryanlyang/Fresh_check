"""Short CPU stages must not receive a checkpoint warning at allocation start."""
import importlib
import pytest

MODULES=['part_ev_transport.submission','part_ev_class_hypothesis.submission','part_ev_decay_hypotheses.submission']

@pytest.mark.parametrize('module',MODULES)
@pytest.mark.parametrize('phase',['prepare','benchmark','summary','dispatch','report','train','evaluate'])
def test_warning_only_on_compute_phases_with_real_headroom(tmp_path,module,phase):
    S=importlib.import_module(module)
    launch=dict(platform='tigris',resources=S.PLATFORMS['tigris'],account='reu-aisocial')
    arm=S.TASKS[-1]['architecture']
    plan=dict(models=[dict(arm=arm,train_hours=1,evaluate_hours=1)])
    row=S.request(tmp_path,launch,phase,arm=arm if phase in ('train','evaluate') else None,plan=plan)
    signals=[v for v in row if v.startswith('--signal=')]
    if phase in ('benchmark','train','evaluate'):
        assert signals==['--signal=B:USR1@900']
        minutes=float(next(v.split('=',1)[1] for v in row if v.startswith('--time=')))
        assert minutes*60>S.POLICY['shutdown_margin']+60
        assert '--gres=gpu:gh200:1' in row
    else:
        assert not signals and not any(v.startswith('--gres=') for v in row)
    if phase=='summary':assert '--time=15' in row

@pytest.mark.parametrize('module',MODULES)
def test_short_compute_allocation_is_rejected_not_given_an_immediate_warning(tmp_path,module):
    S=importlib.import_module(module)
    launch=dict(platform='tigris',resources=S.PLATFORMS['tigris'],account='reu-aisocial')
    arm=S.TASKS[-1]['architecture'];plan=dict(models=[dict(arm=arm,train_hours=.25,evaluate_hours=.25)])
    with pytest.raises(ValueError,match='too short'):S.request(tmp_path,launch,'train',arm=arm,plan=plan)
