import copy
import json
import pytest
import torch
from part_ev_modes_identity import engine as E
from part_ev_modes import runtime as R,verification as V
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision


@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize('traced',[False,True])
def test_actual_common_z_native_modes_and_fresh_twin_repeats(traced):
    result=E.experiment(R,V,torch.device('cpu'),0,1,capture=capture_rank_state,
        restore=restore_rank_state,precision=model_precision,traced=traced)
    assert result['optimizer_steps']==0 and not result['compares_classifier_logits']
    assert len(result['restorations'])==len(result['contrasts'])==6
    for checks in result['restorations'].values():assert all(c['exact'] for c in checks.values())
    assert all(not names for names in result['missing_gradients'].values())
    for comparison in result['contrasts'].values():
        assert comparison['first_out_of_bound_feature'] is None
        assert comparison['first_exact_feature_difference'] is None
        assert comparison['gradients']['within_forward_bounds'] and comparison['rng']['exact']
        assert comparison['parameters']['exact'] and comparison['buffers']['exact']
        assert {'H8','class_0','class_1','z'}<=comparison['features'].keys()
        assert comparison['features']['H8']['layouts_left'][0]['shape']==[11,8,128]
        if traced:
            assert {'embedding','pair_bias',*{'H'+str(i) for i in range(1,9)}}<=comparison['features'].keys()
            assert comparison['batchnorm_trace']['first_output_difference'] is None
    assert len(json.dumps(result,allow_nan=False))<8*2**20
    json.dumps(E.concise(result),allow_nan=False)


def test_numerical_features_report_first_stage_and_ratio_instead_of_approving():
    a=torch.zeros(11,4,128);b=a.clone();b[2,3,63]=3e-6
    error=E.feature_error(a,b,rtol=1e-5,atol=1e-6)
    assert not error['within_forward_bounds'] and error['out_of_bounds_elements']==1
    assert error['max_tolerance_ratio']==pytest.approx(3.)
    assert error['shape']==[11,4,128]
    features={'embedding':[torch.zeros(1)],'H1':[torch.zeros(1)],'H8':[a],'z':[torch.zeros(1)]}
    trial=dict(features=features,feature_order=list(features),gradients={'weight':torch.ones(1)},
        loss=torch.zeros(()),parameters={'weight':torch.ones(1)},buffers={},rng={},trace={})
    changed=copy.deepcopy(trial);changed['features']['H8'][0]=b
    bounds=dict(forward_rtol=1e-5,forward_atol=1e-6,gradient_rtol=1e-4,gradient_atol=1e-5,
        stats_rtol=1e-5,stats_atol=1e-6)
    row=E.compare_trials(trial,changed,bounds)
    assert row['first_exact_feature_difference']==row['first_out_of_bound_feature']=='H8'
    assert row['parameters']['exact'] and row['rng']['exact']
    json.dumps(row,allow_nan=False)


@pytest.mark.parametrize('actual',[torch.ones(2),torch.zeros(3),torch.zeros(2,dtype=torch.float64),
                                torch.tensor([float('nan'),0.]),torch.tensor([float('inf'),0.])])
def test_bad_features_are_never_reported_exact_or_within_bound(actual):
    row=E.feature_error(torch.zeros(2),actual,rtol=1e-5,atol=1e-6)
    assert not row['exact'] and not row['within_forward_bounds']
    json.dumps(row,allow_nan=False)


def test_feature_and_bn_hooks_are_cleaned_up_after_forward_failure():
    base=R.build_model(trim=False)
    before={n:(len(m._forward_hooks),len(m._forward_pre_hooks)) for n,m in base.named_modules()}
    with pytest.raises(RuntimeError,match='fixture'):
        with E.trace_features(base,True),E.trace_batchnorm(base,True):raise RuntimeError('fixture')
    after={n:(len(m._forward_hooks),len(m._forward_pre_hooks)) for n,m in base.named_modules()}
    assert before==after


def test_diagnostic_honors_stop_without_stepping_or_collecting_false_success():
    def stop():raise TimeoutError('stop fixture')
    with pytest.raises(TimeoutError,match='stop fixture'):
        E.experiment(R,V,torch.device('cpu'),0,1,capture=capture_rank_state,
            restore=restore_rank_state,precision=model_precision,stop=stop)
