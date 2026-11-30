import pytest
import torch
from part_ev_class_hypothesis import runtime as R,verification as V,restart as S
from part_ev_class_hypothesis.config import recipe,COUNTS
from part_ev_fullscale.protocol import learning_rate
from part_ev_fullscale.optimizer import optimizer_metadata

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)

def test_actual_ranger_learning_and_complete_restart(tmp_path):
    base,model,opt,scaler,record=V.learning('hypothesis',torch.device('cpu'))
    assert record['successful_updates']==16 and record['changes']
    metadata=optimizer_metadata(base,opt)
    assert metadata
    result=S.probe(base,model,opt,scaler,torch.device('cpu'),0,1,tmp_path)
    assert result['full_state'] and len(result['trials'])==4

def test_lr_boundaries_and_no_distributed_substitution():
    assert learning_rate(699999,recipe())==.001
    assert learning_rate(700000,recipe())<.001
    assert learning_rate(999999,recipe())==pytest.approx(1e-5)
    with pytest.raises(ValueError):R.fresh('hypothesis',torch.device('cpu'),2)

def test_missing_or_nonfinite_restart_and_failure_probes():
    with pytest.raises(ValueError):S.compare(torch.tensor([1.]),torch.tensor([1.001]))
    with pytest.raises(ValueError):S.compare(torch.tensor([float('nan')]),torch.tensor([1.]))
    with pytest.raises(ValueError):S.compare(torch.tensor([1]),torch.tensor([2]))
    assert V.rejection('hypothesis',torch.device('cpu'))['empty_input']

def test_device_boundary_gate_runs_active_checkpoint_and_structural_contracts():
    assert V.boundaries(torch.device('cpu'))['checkpoint_particles']==65

def test_enabled_grad_scaler_overflow_skips_ranger_and_roundtrips_complete_state():
    base,model,opt,_=R.fresh('hypothesis',torch.device('cpu'),1,trim=False)
    scaler=torch.amp.GradScaler('cpu',enabled=True,init_scale=128.)
    values,y=R.tensors(R.fixed_batch(8,7),torch.device('cpu'))
    assert not R.step(base,model,opt,scaler,values,y,0,1,amp=False)['skipped']
    original=S.snapshot(base,opt,scaler)
    assert original['scaler'] and original['scaler']['scale']==128.
    S.load(original,base,opt,scaler)
    hook=next(base.parameters()).register_hook(lambda gradient:torch.full_like(gradient,torch.inf))
    try:row=R.step(base,model,opt,scaler,values,y,1,1,amp=False)
    finally:hook.remove()
    assert row['skipped']==1 and scaler.get_scale()==64.
    S.compare(opt.state_dict(),original['optimizer'],exact=True)
    for name,parameter in base.named_parameters():S.compare(parameter,original['model'][name],exact=True)
    assert not R.step(base,model,opt,scaler,values,y,2,1,amp=False)['skipped']
