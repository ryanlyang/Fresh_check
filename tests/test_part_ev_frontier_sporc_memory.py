"""CPU/fake-allocator lifecycle tests. These do not claim CUDA feasibility."""
from contextlib import contextmanager,nullcontext
from copy import deepcopy
import random
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from part_ev_fullscale.optimizer import Ranger
from part_ev_frontier_sporc.context import Context
from part_ev_frontier_sporc import memory_lifecycle as L,memory_evidence as E
from part_ev_frontier_sporc.memory_policy import POLICY
from tests._sporc_memory_fixture import sample,phase,attach

torch.set_num_threads(1)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.mod=torch.nn.Module();self.mod.use_amp=False
        self.mod.fc=torch.nn.Linear(17,10)
    def forward(self,points,features,vectors,mask):return self.mod.fc(features.mean(-1))


def fake_cuda(monkeypatch):
    row=dict(allocated=100,reserved=200,peak_allocated=100,peak_reserved=200,retries=0,ooms=0)
    calls=[]
    monkeypatch.setattr(torch.cuda,'synchronize',lambda device:calls.append('sync'))
    monkeypatch.setattr(torch.cuda,'device',lambda device:nullcontext())
    monkeypatch.setattr(torch.cuda,'memory_allocated',lambda device:row['allocated'])
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda device:row['reserved'])
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda device:row['peak_allocated'])
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda device:row['peak_reserved'])
    monkeypatch.setattr(torch.cuda,'memory_stats',lambda device:{'num_alloc_retries':row['retries'],'num_ooms':row['ooms'],
        'allocated_bytes.all.current':row['allocated'],'reserved_bytes.all.current':row['reserved'],
        'allocated_bytes.all.peak':row['peak_allocated'],'reserved_bytes.all.peak':row['peak_reserved']})
    def empty():calls.append('empty');row['reserved']=row['allocated']
    monkeypatch.setattr(torch.cuda,'empty_cache',empty)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda *a:pytest.fail('Mid-phase high-water reset'))
    monkeypatch.setattr(L.gc,'collect',lambda:calls.append('gc'))
    return row,calls,SimpleNamespace(type='cuda',index=0)


def test_boundary_releases_unused_cache_but_preserves_every_peak(monkeypatch):
    state,calls,device=fake_cuda(monkeypatch);base=Toy()
    record=L.boundary(base,device)
    assert record['before']['reserved']==200 and record['after']['reserved']==100
    assert record['after']['peak_reserved']==200 and record['gradients_cleared'] is True
    assert calls.count('empty')==calls.count('gc')==1


def test_phase_does_not_flush_per_update_or_erase_failed_peak(monkeypatch):
    state,calls,device=fake_cuda(monkeypatch);base=Toy();trace=L.Trace(base,device)
    with trace.phase('training'):
        for _ in range(20):state.update(reserved=950,peak_reserved=950,allocated=100)
    observed=trace.finish();record=observed['phases'][0]
    assert calls.count('empty')==2 and observed['final']['reserved']==100
    assert observed['final']['peak_reserved']==record['finish']['peak_reserved']==950
    with pytest.raises(ValueError,match='headroom'):E.phase(record,1000,name='training')


def test_boundary_does_not_change_weights_buffers_optimizer_rng_modes_or_clock():
    ctx=Context('template');base=Toy();opt=Ranger(base.parameters())
    for _ in range(7):
        opt.zero_grad(set_to_none=True);base.mod.fc(torch.ones(4,17)).sum().backward();opt.step()
    weights=deepcopy(base.state_dict());optimizer=deepcopy(opt.state_dict())
    rng=torch.get_rng_state().clone();python=random.getstate();numpy=np.random.get_state()
    modes={n:m.training for n,m in base.named_modules()}
    with L.Phase('validation',base,torch.device('cpu')):pass
    ctx.restart.compare(base.state_dict(),weights,exact=True);ctx.restart.compare(opt.state_dict(),optimizer,exact=True)
    assert torch.equal(torch.get_rng_state(),rng) and random.getstate()==python
    current=np.random.get_state();assert current[0]==numpy[0] and np.array_equal(current[1],numpy[1]) and current[2:]==numpy[2:]
    assert {n:m.training for n,m in base.named_modules()}==modes and all(p.grad is None for p in base.parameters())


def test_exception_is_not_a_successful_phase(monkeypatch):
    state,calls,device=fake_cuda(monkeypatch);base=Toy()
    with pytest.raises(RuntimeError,match='fixture'):
        with L.Phase('training',base,device) as record:raise RuntimeError('fixture')
    assert record['passed'] is False
    with pytest.raises(ValueError):E.phase(record,1000,name='training')


@pytest.mark.parametrize('fault',('missing','rank','policy','scope','cleanup','decreased','erased_final','peak','oom','inference','validation','duration','nested_peak'))
def test_authenticated_trace_rejects_missing_or_misleading_memory(fault):
    model=dict(memory=[dict(rank=i,allocated=2**30,reserved=2*2**30) for i in range(2)],
        validation={},inference={n:{} for n in ('throughput','latency','full_validation')})
    attach(model,'template','candidate');E.validate(model,'template','candidate',40*2**30)
    trace=model['memory_trace'][0];p=trace['phases'][0]
    if fault=='missing':trace['phases'].pop()
    elif fault=='rank':trace['rank']=1
    elif fault=='policy':trace['policy']['phase_peak_resets']=True
    elif fault=='scope':p['scope']='root_only'
    elif fault=='cleanup':p['enter']['gradients_cleared']=False
    elif fault=='decreased':p['enter']['before']['peak_reserved']+=1
    elif fault=='erased_final':trace['final']['peak_reserved']-=1
    elif fault=='peak':p['finish']['peak_reserved']=37*2**30
    elif fault=='oom':p['finish']['ooms']=1
    elif fault=='inference':model['inference']['full_validation'].pop('memory_phase')
    elif fault=='validation':model['validation']['memory_phase'].pop()
    elif fault=='duration':p['seconds']=0.
    elif fault=='nested_peak':model['inference']['latency']['memory_phase']['finish']['peak_reserved']+=1
    with pytest.raises((ValueError,KeyError)):E.validate(model,'template','candidate',40*2**30)


def test_exact_user_failure_stays_rejected_despite_low_current_reservation():
    record=phase('training');bad=int(35.697*2**30);capacity=int(39.516*2**30)
    record['finish']['peak_reserved']=bad
    assert record['leave']['after']['reserved']==2*2**30  # Subsequent cleanup cannot absolve it.
    with pytest.raises(ValueError,match='headroom'):E.phase(record,capacity,name='training')


def test_phase_timing_cannot_omit_measured_work_or_cleanup():
    model=dict(memory=[dict(rank=i,allocated=2**30,reserved=2*2**30) for i in range(2)],
        validation={'seconds':2.},inference={n:{'seconds':1.} for n in ('throughput','latency','full_validation')},
        training=[{'elapsed_seconds':3.} for _ in range(2)],stress=[{'elapsed_seconds':2.} for _ in range(2)],
        finite_file=dict(processing_seconds=3.,write_seconds=.2,read_seconds=.1))
    attach(model,'template','candidate');E.validate(model,'template','candidate',40*2**30)
    bad=deepcopy(model);bad['memory_trace'][0]['phases'][0]['seconds']=.1
    with pytest.raises(ValueError,match='measured training'):E.validate(bad,'template','candidate',40*2**30)
    bad=deepcopy(model);bad['validation']['seconds']=.01
    with pytest.raises(ValueError,match='cleanup cost'):E.validate(bad,'template','candidate',40*2**30)


def test_actual_streaming_validation_uses_production_boundary_and_includes_cost(monkeypatch):
    ctx=Context('template');R=ctx.runtime;base=Toy();calls=[];original=L.boundary
    def boundary(*a,**kw):calls.append(True);return original(*a,**kw)
    monkeypatch.setattr(L,'boundary',boundary)
    result=ctx.engine.validate(base,iter([R.fixed_batch(512,3)]),torch.device('cpu'),0,1,512)
    assert result['events']==512 and len(calls)==2 and result['memory_phase'][0]['passed']
    mem=result['memory_phase'][0]
    assert result['seconds']>=mem['seconds']>=mem['enter']['seconds']+mem['leave']['seconds']
    assert mem['enter']['gradients_cleared'] and mem['leave']['gradients_cleared']
    # CPU mechanism execution is not admitted as a CUDA memory proof.
    with pytest.raises(ValueError):E.phase({k:v for k,v in mem.items() if k!='rank'},40*2**30,name='validation')


def test_inference_keeps_original_cases_and_warmups_and_cleans_only_between_cases(monkeypatch):
    ctx=Context('template');base=Toy();calls=[];native=ctx.source('runtime');fixed=native.fixed_batch
    @contextmanager
    def audit(*a,**kw):yield dict(passed=True)
    monkeypatch.setattr(ctx.precision,'audit_precision',audit)
    def fixture(batch,particles):calls.append((batch,particles));return fixed(batch,particles)
    monkeypatch.setattr(native,'fixed_batch',fixture)
    record=ctx.benchmark.inference(base,torch.device('cpu'))
    assert calls==[(256,128),(1,128),(512,128)]
    for name,warm,steps in (('throughput',10,20),('latency',10,100),('full_validation',1,3)):
        r=record[name];assert r['warmup']==warm and r['steps']==steps and r['particles']==128
        assert r['memory_phase']['scope']=='root_only' and r['memory_phase']['passed']


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Real CUDA allocator unavailable locally')
def test_real_cuda_cache_cleanup_preserves_live_tensor_and_high_water():
    device=torch.device('cuda',0);base=Toy().to(device)
    live=torch.ones(1024,device=device);unused=torch.empty(2**20,device=device);del unused
    before=L.snapshot(device);row=L.boundary(base,device)
    assert live.sum().item()==1024 and row['after']['peak_reserved']>=before['peak_reserved']
    assert row['after']['peak_allocated']>=before['peak_allocated']
