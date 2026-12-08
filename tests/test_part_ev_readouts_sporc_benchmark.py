"""Contract tests for worker wiring, admission handoff and benchmark phases."""
from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc.config import REGISTRY

ROOT=Path(__file__).resolve().parents[1]


def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def replace_closure(monkeypatch,fn,name,value):
    cell=fn.__closure__[fn.__code__.co_freevars.index(name)];monkeypatch.setattr(cell,'cell_contents',value)


@pytest.mark.parametrize('method',REGISTRY)
def test_pipeline_schedules_dispatch_now_and_requires_passing_summary(tmp_path,monkeypatch,method):
    cli=script('submit_part_ev_readouts_sporc');ctx=Context(method);P=ctx.protocol;S=ctx.submission;calls=[]
    monkeypatch.setattr(cli,'ROOT',tmp_path);monkeypatch.setattr(cli,'Context',lambda _:ctx)
    monkeypatch.setattr(cli,'proposal',lambda *a,**kw:dict(environment={'fixture':True},data='sealed_train_val',auto_production=True,account='reu-aisocial'))
    monkeypatch.setattr(P,'check_storage',lambda *a,**kw:None)
    monkeypatch.setattr(S,'dirty_relevant',lambda *a:[])
    monkeypatch.setattr(S,'preflight',lambda *a,**kw:None)
    monkeypatch.setattr(S,'freeze',lambda *a:a[2])
    def submit(output,launch,phase,**kw):calls.append((phase,kw['dependency']));return str(len(calls)+100)
    monkeypatch.setattr(S,'submit_one',submit)
    output=tmp_path/'checkpoints/part_ev_readouts_sporc'/method
    cli.launch(cli.parse(['--mode','pipeline','--model',method,'--output',str(output),'--reviewed']))
    assert calls==[('prepare',None),('benchmark','afterok:101'),('summary','afterany:102'),('dispatch','afterok:103')]


def test_failed_benchmark_publishes_incomplete_and_can_never_auto_train(tmp_path,monkeypatch):
    ctx=Context('origin');R=ctx.runtime;P=ctx.protocol;B=ctx.benchmark
    monkeypatch.setattr(R,'root_call',lambda fn,*a:fn())
    source=ctx.source('benchmark')
    monkeypatch.setattr(source,'metric_probe',lambda:(_ for _ in ()).throw(ValueError('synthetic failure')))
    spec=dict(content_hash='a'*64,source_sha256='b'*64,data_contents_sha256='c'*64,environment={},prepared_evidence_sha256='e'*64)
    with pytest.raises(ValueError,match='synthetic failure'):B.run(tmp_path,spec,{'content_hash':'d'*64},torch.device('cpu'),0,1,{})
    saved=P.checked(tmp_path/'benchmark.json')
    assert saved['complete'] is False and 'synthetic failure' in saved['error']
    assert not ctx.evidence.summarize(saved,spec,{})['passed']


@pytest.mark.parametrize('preflight_passes',(False,True))
def test_radiation_proxy_preflight_executes_before_root_stream_work(tmp_path,monkeypatch,preflight_passes):
    from tests._radiation_fixture import proxy_fixture
    from part_ev_radiation import proxy_checks
    ctx=Context('radiation');R=ctx.runtime;calls=[]
    monkeypatch.setattr(R,'root_call',lambda fn,*a:fn())
    monkeypatch.setattr(R,'all_call',lambda fn,*a:fn())
    monkeypatch.setattr(R,'gather',lambda value,*a:[value])
    def preflight(device):
        calls.append('proxy')
        if not preflight_passes:raise FloatingPointError('synthetic proxy failure')
        return proxy_fixture()
    def metrics():
        calls.append('metrics')
        raise RuntimeError('intentional stop before accessing stream')
    monkeypatch.setattr(proxy_checks,'check',preflight)
    monkeypatch.setattr(ctx.source('benchmark'),'metric_probe',metrics)
    spec=dict(content_hash='a'*64,source_sha256='b'*64,data_contents_sha256='c'*64,environment={},prepared_evidence_sha256='e'*64)
    with pytest.raises((FloatingPointError,RuntimeError)):
        ctx.benchmark.run(tmp_path,spec,{'content_hash':'d'*64},torch.device('cpu'),0,1,{})
    saved=ctx.protocol.checked(tmp_path/'benchmark.json')
    assert calls==(['proxy','metrics'] if preflight_passes else ['proxy'])
    assert saved['complete'] is False and saved['models']=={}
    if preflight_passes:assert saved['checks']['proxy_preflight'][0]['rank']==0
    assert not ctx.evidence.summarize(saved,spec,{})['passed']


@pytest.mark.parametrize('method',REGISTRY)
def test_full_state_contains_both_visible_cuda_generators_without_claiming_gpu_execution(method):
    ctx=Context(method)
    if method=='grammar':
        from part_ev_shower_grammar.backend import OracleBackend
        ctx.backend=OracleBackend()
    R=ctx.runtime;S=ctx.restart;base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    try:
        gens={s:torch.Generator().get_state() for s in ('train','val')}
        state=ctx.engine.initial_state();row=S.snapshot(base,opt,scaler,state,{'fixture':'metadata'},loader_generators=gens,world=1)
        row['world_size']=2;row['rank_states']=[deepcopy(row['rank_states'][0]) for _ in range(2)]
        for rank in row['rank_states']:
            rank['rng']['cuda']=[torch.zeros(16,dtype=torch.uint8) for _ in range(2)]
            rank['scaler']=torch.amp.GradScaler('cpu',enabled=True).state_dict()
        assert S.validate_payload(row,base,{'fixture':'metadata'},cuda_bytes=16,world=2)
        for kind in ('missing_rng','missing_scaler','rank_disagreement'):
            bad=deepcopy(row)
            if kind=='missing_rng':bad['rank_states'][1]['rng']['cuda'].pop()
            elif kind=='missing_scaler':del bad['rank_states'][0]['scaler']['_growth_tracker']
            else:bad['rank_states'][1]['scaler']['scale']/=2
            with pytest.raises(ValueError):S.validate_payload(bad,base,{'fixture':'metadata'},cuda_bytes=16,world=2)
    finally:ctx.model.close(base)


def test_measure_refuses_truncated_windows_before_execution():
    B=Context('origin').benchmark
    with pytest.raises(ValueError,match='Complete measured windows'):
        B.measure(None,None,None,None,None,None,0,2,warmup=20,steps=4200,windows=[4000])


@pytest.mark.parametrize('method',REGISTRY)
def test_executed_cpu_model_continuation_uses_recreated_stream_and_exact_disk_state(method,tmp_path,monkeypatch):
    import part_ev_readouts_sporc.benchmark as module
    ctx=Context(method);R=ctx.runtime
    if method=='grammar':
        from part_ev_shower_grammar.backend import OracleBackend
        ctx.backend=OracleBackend()
    starts=[];stopped=[]
    class Loader:
        def __init__(self):self.generator=torch.Generator().manual_seed(101)
        def __iter__(self):
            torch.randint(0,100,(1,),generator=self.generator);starts.append(True)
            return (R.fixed_batch(4,7+i%3) for i in range(20))
    monkeypatch.setattr(module,'build_loader',lambda *a,**kw:(Loader(),None))
    monkeypatch.setattr(module,'shutdown_loader',lambda loader:stopped.append(loader))
    proof=ctx.benchmark.real_model_continuation({'inventory':{}},tmp_path,torch.device('cpu'),0,1)
    assert proof['passed'] and proof['exact_restore'] and proof['private_generator_exact']
    assert proof['world_size']==1  # Synthetic stream/CPU: cannot pass two-A100 admission.
    assert len(starts)==len(stopped)==2 and proof['first_input_sha256']==proof['reference_input_sha256']
