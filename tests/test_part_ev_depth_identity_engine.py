import copy
import json
import pytest
import torch
from part_ev_depth_identity import engine as E
from part_ev_depth_routing import runtime as R,verification as V
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_screen.precision import model_precision

@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)

def test_comparisons_measure_small_bn_drift_without_excusing_exact_counters():
    before={'running_mean':torch.tensor([.3,-.1]),'num_batches_tracked':torch.tensor(1)}
    after=E.cpu(before);after['running_mean'][0]+=1e-7
    row=E.compare(before,after)
    assert not row['exact'] and row['within_forward_bounds'] and row['differing_leaves']==1
    assert 0<row['max_abs']<1e-6
    after['num_batches_tracked']+=1
    assert not E.compare(before,after)['within_forward_bounds']
    json.dumps(row,allow_nan=False)

@pytest.mark.parametrize('before,after',[
    (torch.zeros(2),torch.ones(3)),(torch.zeros(2),torch.zeros(2,dtype=torch.float64)),
    (torch.tensor([float('nan')]),torch.tensor([float('nan')])),
    (torch.tensor([float('inf')]),torch.tensor([float('inf')])),
    ({'a':1},{'b':1}),([1],[1,2]),(True,1),
])
def test_invalid_or_nonfinite_state_never_reported_exact(before,after):
    row=E.compare(before,after)
    assert not row['exact'];json.dumps(row,allow_nan=False)

def test_every_leaf_scanned_and_reports_stay_bounded():
    a={str(i):torch.zeros(3) for i in range(50)};b={n:x+float(n) for n,x in a.items()}
    row=E.compare(a,b)
    assert row['leaves']==50 and row['differing_leaves']==49
    assert len(row['first_mismatches'])==len(row['largest_errors'])==12 and row['max_abs']==49

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.linear=torch.nn.Linear(4,10);self.bn=torch.nn.BatchNorm1d(10);self.drop=torch.nn.Dropout(.2)
    def forward(self,x):return self.drop(self.bn(self.linear(x)))

def test_running_buffer_only_change_identified_without_optimizer_steps():
    torch.manual_seed(101);base=Toy();opt=build_optimizer(base,dict(optimizer='Weaver_RAdam_plus_Lookahead'))
    initial=E.cpu(base.state_dict());rng=capture_rank_state(base);values=[torch.randn(8,4)];labels=torch.arange(8)
    def run():return E.run_trial(base,opt,initial,rng,values,labels,R=R,capture=capture_rank_state,
        restore=restore_rank_state,precision=lambda *a,**k:__import__('contextlib').nullcontext(),amp=False,trace=True)
    a=run();b=run()
    # Fault injection changes detached evidence only, after backward. Changing
    # a live BN buffer during forward would invalidate its saved autograd tensor.
    b['buffers']['bn']['running_mean'].add_(1e-4)
    b['trace']['bn'][0]['after']['running_mean'].add_(1e-4)
    row=E.compare_trials(a,b)
    assert row['prediction']['exact'] and row['gradients']['exact'] and row['rng']['exact']
    assert not row['buffers']['exact']
    assert row['buffers']['max_abs']>1e-5 and row['parameters']['exact']
    assert all(a[k]['exact'] and b[k]['exact'] for k in ('initial_restore','rng_restore','parameters_unchanged','optimizer_unchanged'))
    assert opt.step_counter==0
    trace=row['batchnorm_trace'];assert trace['first_input_difference'] is None

def test_trace_hooks_removed_on_failure():
    base=Toy();before=(len(base.bn._forward_pre_hooks),len(base.bn._forward_hooks))
    with pytest.raises(RuntimeError):
        with E.trace_batchnorm(base,True):raise RuntimeError('fixture')
    assert before==(len(base.bn._forward_pre_hooks),len(base.bn._forward_hooks))

@pytest.mark.parametrize('traced',[False,True])
def test_full_native_repeat_routing_and_fresh_allocation_diagnostic_cpu(traced):
    row=E.experiment(R,V,torch.device('cpu'),0,1,capture=capture_rank_state,
        restore=restore_rank_state,precision=model_precision,traced=traced)
    assert len(row['contrasts'])==len(row['restorations'])==6 and row['optimizer_steps']==0
    for checks in row['restorations'].values():assert all(v['exact'] for v in checks.values())
    for value in row['contrasts'].values():
        assert value['original_final_exact_state_gate'] and value['gradients']['within_forward_bounds']
        if traced:
            assert value['batchnorm_trace']['first_input_difference'] is None
            assert all(m['calls_left']==m['calls_right']==1 for m in value['batchnorm_trace']['modules'])
    json.dumps(row,allow_nan=False)
