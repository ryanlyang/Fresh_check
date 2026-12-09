"""Executed scaler-only restoration fixtures; no real GPU behavior is claimed."""
from copy import deepcopy
import pytest
import torch
from part_ev_fullscale.optimizer import Ranger
from part_ev_fullscale.checkpoint import capture_rank_state
from part_ev_radiation import stress_calibration as C
from part_ev_radiation.stress_policy import validate,MAX_ATTEMPTS


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.mod=torch.nn.Linear(2,2);self.mod.use_amp=False
        self.register_buffer('counter',torch.tensor(0));self._counter=0


class Scaler:
    def __init__(self):self.state=dict(scale=128.,_growth_tracker=0,growth_factor=2.,backoff_factor=.5,growth_interval=2000)
    def is_enabled(self):return True
    def get_scale(self):return self.state['scale']
    def state_dict(self):return deepcopy(self.state)
    def load_state_dict(self,state):self.state=deepcopy(state)


def setup(monkeypatch,*,skip_until=32.,direction=0,measured_skip=False):
    torch.manual_seed(817);model=Model();opt=Ranger(model.parameters());scaler=Scaler();starts=[];logs=[]
    monkeypatch.setattr(C.R,'stopped',lambda:False);monkeypatch.setattr(C.R,'log',lambda stage,**row:logs.append((stage,row)))
    def step(model,opt,scaler,*a,**kw):
        starts.append(dict(model=C.S.cpu_copy(model.state_dict()),optimizer=C.S.cpu_copy(opt.state_dict()),
            rng=capture_rank_state(model),counter=model._counter,scale=scaler.get_scale()))
        before=scaler.get_scale();skip=before>skip_until or (measured_skip and len(starts)>1)
        model.counter+=1;model._counter+=1;torch.rand(3)
        if skip:scaler.state['scale']/=2
        else:
            opt.zero_grad(set_to_none=True)
            sum(p.square().sum() for p in model.parameters()).backward();opt.step();scaler.state['_growth_tracker']+=1
        return dict(loss=2.,skipped=int(skip),scale=scaler.get_scale(),lookahead=opt.step_counter,
            gradient_norm=None if skip else 1.,physics=dict(direction_failures=direction,supported_pairs=0))
    monkeypatch.setattr(C.R,'step',step)
    return model,opt,scaler,starts,logs


def test_calibration_replays_exact_rng_model_buffers_and_ranger_retaining_only_scale(monkeypatch):
    model,opt,scaler,starts,logs=setup(monkeypatch)
    result,proof=C.measured_step(model,opt,scaler,[],torch.zeros(1),0,'duplicate',amp=True)
    assert [s['scale'] for s in starts]==[128.,64.,32.,32.]
    assert [r['skipped'] for r in proof['history']]==[1,1,0]
    for s in starts[1:]:
        C.S.compare(s['model'],starts[0]['model'],exact=True)
        C.S.compare(s['optimizer'],starts[0]['optimizer'],exact=True)
        C.S.compare(s['rng'],starts[0]['rng'],exact=True)
        assert s['counter']==starts[0]['counter']==0
    assert not result['skipped'] and opt.step_counter==1 and model._counter==1 and model.counter==1
    assert proof['measured_scale']==32. and proof['retained_pilot_updates']==0
    validate(proof);assert len(logs)==4


def test_persistent_overflow_is_bounded_and_never_a_success(monkeypatch):
    model,opt,scaler,starts,_=setup(monkeypatch,skip_until=0.)
    with pytest.raises(ValueError,match='calibration exhausted'):
        C.measured_step(model,opt,scaler,[],torch.zeros(1),0,'soft',amp=True)
    assert len(starts)==MAX_ATTEMPTS and opt.step_counter==0 and model._counter==0 and model.counter==0


def test_geometry_failure_is_not_retried_or_reclassified_as_scaler_warmup(monkeypatch):
    model,opt,scaler,starts,_=setup(monkeypatch,direction=1)
    with pytest.raises(ValueError,match='physical direction failure'):
        C.measured_step(model,opt,scaler,[],torch.zeros(1),0,'null_pt',amp=True)
    assert len(starts)==1 and opt.step_counter==0


def test_measured_skip_remains_failure_after_successful_pilot(monkeypatch):
    model,opt,scaler,starts,_=setup(monkeypatch,skip_until=128.,measured_skip=True)
    with pytest.raises(ValueError,match='measured stress failed'):
        C.measured_step(model,opt,scaler,[],torch.zeros(1),0,'duplicate',amp=True)
    assert len(starts)==2 and opt.step_counter==0


def test_corrupted_skip_cannot_hide_an_optimizer_or_parameter_update(monkeypatch):
    model,opt,scaler,starts,_=setup(monkeypatch);original=C.R.step
    def corrupt(*args,**kw):
        row=original(*args,**kw)
        with torch.no_grad():next(model.parameters()).view(-1)[0]+=1
        return row
    monkeypatch.setattr(C.R,'step',corrupt)
    with pytest.raises(ValueError,match='Exact tensor'):
        C.measured_step(model,opt,scaler,[],torch.zeros(1),0,'duplicate',amp=True)
    assert len(starts)==1 and opt.step_counter==0


def test_real_cpu_gradscaler_backoff_and_per_optimizer_state_are_restored(monkeypatch):
    # Explicit overflow injection exercises the real PyTorch scaler lifecycle;
    # it is not a reproduction of the A100 failure or an FP16 GPU test.
    model=Model();opt=Ranger(model.parameters());scaler=torch.amp.GradScaler('cpu',init_scale=128.)
    monkeypatch.setattr(C.R,'stopped',lambda:False);monkeypatch.setattr(C.R,'log',lambda *a,**kw:None)
    calls=[]
    def step(model,opt,scaler,*a,**kw):
        before=scaler.get_scale();calls.append(before);opt.zero_grad(set_to_none=True)
        loss=sum(p.square().sum() for p in model.parameters())
        scaler.scale(loss).backward()
        if before>32.:
            next(model.parameters()).grad.fill_(float('inf'))
        scaler.unscale_(opt);scaler.step(opt);scaler.update()
        skipped=int(scaler.get_scale()<before)
        return dict(loss=float(loss.detach()),skipped=skipped,scale=scaler.get_scale(),lookahead=opt.step_counter,
            gradient_norm=None if skipped else 1.,physics=dict(direction_failures=0,supported_pairs=0))
    monkeypatch.setattr(C.R,'step',step)
    result,proof=C.measured_step(model,opt,scaler,[],torch.zeros(1),0,'duplicate',amp=False)
    assert calls==[128.,64.,32.,32.] and not result['skipped'] and opt.step_counter==1
    assert scaler.state_dict()['_growth_tracker']==1
    validate(proof)


@pytest.mark.parametrize('fault',['missing_backoff','retained_update','bad_directions','no_success','wrong_scale','unrestored'])
def test_independent_admission_rejects_malformed_calibration(fault,monkeypatch):
    model,opt,scaler,_,_=setup(monkeypatch)
    _,proof=C.measured_step(model,opt,scaler,[],torch.zeros(1),0,'duplicate',amp=True)
    if fault=='missing_backoff':proof['history'][0]['scale_after']=128.
    elif fault=='retained_update':proof['retained_pilot_updates']=1
    elif fault=='bad_directions':proof['history'][0]['direction_failures']=1
    elif fault=='no_success':proof['history'].pop()
    elif fault=='wrong_scale':proof['measured_scale']=128.
    else:proof['only_scale_changed']=False
    with pytest.raises(ValueError):validate(proof)
