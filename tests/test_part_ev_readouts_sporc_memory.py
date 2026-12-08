"""Readouts' actual wiring to shared lifecycle; CPU is not GPU admission."""
from contextlib import contextmanager
from copy import deepcopy
import pytest
import torch
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc.config import REGISTRY
from part_ev_frontier_sporc import memory_lifecycle as L
from tests.test_part_ev_frontier_sporc_memory import Toy

torch.set_num_threads(1)


@pytest.mark.parametrize('method',REGISTRY)
def test_readouts_validation_uses_same_boundary_with_native_population(method,monkeypatch):
    ctx=Context(method);base=Toy();base.study_architecture='control';calls=[];boundary=L.boundary
    def observe(*a,**kw):calls.append(True);return boundary(*a,**kw)
    monkeypatch.setattr(L,'boundary',observe)
    result=ctx.engine.validate(base,iter([ctx.runtime.fixed_batch(512,3)]),torch.device('cpu'),0,1,512)
    assert len(calls)==2 and result['events']==512
    assert result['physical_counts']==dict(jets=512,method=None,health=None)
    phase=result['memory_phase'][0]
    assert phase['passed'] and phase['enter']['gradients_cleared'] and phase['leave']['gradients_cleared']
    assert result['seconds']>=phase['seconds']>=phase['enter']['seconds']+phase['leave']['seconds']


@pytest.mark.parametrize('method',REGISTRY)
def test_readouts_inference_keeps_native_inputs_and_full_capacity_cases(method,monkeypatch):
    ctx=Context(method);base=Toy();native=ctx.source('runtime');calls=[];fixed=native.fixed_batch
    @contextmanager
    def audit(*a,**kw):yield dict(passed=True)
    monkeypatch.setattr(ctx.precision,'audit_precision',audit)
    def fixture(batch,n):calls.append((batch,n));return fixed(batch,n)
    monkeypatch.setattr(native,'fixed_batch',fixture)
    record=ctx.benchmark.inference(base,torch.device('cpu'))
    assert calls==[(256,128),(1,128),(512,128)]
    for name,warm,steps in (('throughput',10,20),('latency',10,100),('full_validation',1,3)):
        row=record[name]
        assert (row['warmup'],row['steps'],row['particles'])==(warm,steps,128)
        assert row['memory_phase']['scope']=='root_only' and row['memory_phase']['passed']


@pytest.mark.parametrize('bad',('trace','policy','restart','phase_peak','phase_cost','preflight'))
def test_readouts_admission_requires_new_raw_execution_evidence(bad,admitted):
    # Reuse synthetic controller data, not observations of real GPU execution.
    ctx,row,spec,launch=admitted;row=deepcopy(row)
    from part_ev_readouts_sporc.artifacts import hashed
    if bad=='trace':row['models']['candidate'].pop('memory_trace')
    elif bad=='policy':row['runtime'].pop('memory_lifecycle')
    elif bad=='restart':row['checks']['restart'][0].pop('memory_lifecycle')
    elif bad=='phase_peak':row['models']['candidate']['memory_trace'][0]['phases'][0]['finish']['peak_reserved']=39*2**30
    elif bad=='phase_cost':row['models']['candidate']['memory_trace'][0]['phases'][0]['seconds']=0
    elif bad=='preflight':
        if ctx.config.method!='radiation':pytest.skip('Radiation-only preflight')
        row['checks']['proxy_preflight'][1]['cases'][0]['finite_gradient']=False
    row=hashed({k:v for k,v in row.items() if k!='content_hash'})
    assert not ctx.evidence.summarize(row,spec,launch)['passed']


# Parameterized fixture is explicitly synthetic and lives in the admission suite.
from tests.test_part_ev_readouts_sporc_evidence import admitted
