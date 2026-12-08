"""Actual-arm accounting regressions; no remote datasets or CUDA claims."""
import pytest
import torch
from part_ev_frontier_sporc.context import Context
from part_ev_reference_frames import observations as O

torch.set_num_threads(1)


@pytest.mark.parametrize('arm',('control','candidate'))
def test_real_full_model_validation_selects_counters_from_actual_arm(arm):
    ctx=Context('frames');R=ctx.runtime;model=ctx.model.build_model(arm,trim=False)
    observed=[]
    def record(_module,_inputs,_output):
        row=O.COUNTERS.get()
        observed.append({k:int(v) for k,v in row.items()})
    handle=model.register_forward_hook(record)
    try:
        result=ctx.engine.validate(model,iter([R.fixed_batch(512,3)]),torch.device('cpu'),0,1,512)
        assert result['events']==512 and result['physical_counts']['jets']==512
        assert model.study_architecture==('control' if arm=='control' else 'frames')
        if arm=='control':
            assert observed==[{}]  # Native control has no physical-frame branch.
            assert result['physical_counts']==dict(O.empty_counts(),jets=512)
        else:
            assert set(observed[0])==set(O.empty_counts())
            assert result['physical_counts']==observed[0]
        ctx.model.assert_clear(model)
    finally:
        handle.remove();ctx.model.close(model)


def test_real_frame_candidate_still_rejects_missing_counter_instrumentation():
    ctx=Context('frames');R=ctx.runtime;model=ctx.model.build_model('candidate',trim=False)
    def lose_counters(_module,_inputs,_output):O.COUNTERS.get().clear()
    handle=model.register_forward_hook(lose_counters)
    try:
        with pytest.raises((ValueError,RuntimeError),match='Missing physical forward counters'):
            ctx.engine.validate(model,iter([R.fixed_batch(512,3)]),torch.device('cpu'),0,1,512)
        ctx.model.assert_clear(model)
    finally:
        handle.remove();ctx.model.close(model)


class LedgerModel(torch.nn.Module):
    """Small finite-file fixture; not the scientific candidate or GPU evidence."""
    def __init__(self,arm,mode):
        super().__init__();self.study_architecture=arm;self.mode=mode
        self.mod=torch.nn.Module();self.mod.use_amp=False;self.mod.fc=torch.nn.Linear(17,10)
    def forward(self,points,features,vectors,mask):
        if self.mode!='missing':
            row=O.COUNTERS.get()
            values=dict(O.empty_counts(),jets=len(features)+(1 if self.mode=='wrong_population' else 0))
            if self.mode=='missing_key':values.pop('unsupported')
            row.update({k:torch.tensor(v,device=features.device,dtype=torch.int64) for k,v in values.items()})
        return self.mod.fc(features.mean(-1))


@pytest.mark.parametrize('arm,mode,passes',(
    ('control','missing',True),('frames','valid',True),('frames','missing',False),
    ('frames','missing_key',False),('frames','wrong_population',False)))
@pytest.mark.parametrize('path',('streaming','finite_file'))
def test_both_evaluators_keep_native_control_separate_from_required_candidate_counts(tmp_path,monkeypatch,arm,mode,passes,path):
    import part_ev_frontier_sporc.benchmark as B
    ctx=Context('frames');R=ctx.runtime;model=LedgerModel(arm,mode)
    events=512 if path=='streaming' else 100000
    batch=R.fixed_batch(events,1)
    if path=='streaming':
        action=lambda:ctx.engine.validate(model,iter([batch]),torch.device('cpu'),0,1,events)
    else:
        record=dict(name='synthetic.root',path='synthetic_metadata_only',num_entries=events)
        spec=dict(inventory=dict(splits={'val':{'files':[record]}}))
        monkeypatch.setattr(B,'finite_validation_loader',lambda *a:iter([batch]))
        action=lambda:ctx.benchmark.finite_file(model,spec,tmp_path,torch.device('cpu'))
    if passes:
        result=action()
        assert result['events']==events and result['physical_counts']==dict(O.empty_counts(),jets=events)
    else:
        with pytest.raises((ValueError,RuntimeError),match='physical|Physical'):
            action()
        assert not (tmp_path/'probes/io/predictions.json').exists()
