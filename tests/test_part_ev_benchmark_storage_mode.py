"""Benchmark-only quota accounting; real bounded CPU checkpoint I/O."""
from importlib import import_module
from itertools import repeat
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch

GIB=2**30

def ctx():return import_module('part_ev_reciprocal_v2_fp32_sporc.context').context()


@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def accounting(monkeypatch,tmp_path,*,auto=False):
    c=ctx();P=c.protocol;launch=dict(output=str(tmp_path),auto_production=auto)
    # Metadata-only arithmetic fixture: represent already authenticated written
    # credit at the displayed v3 threshold, without creating GiBs of payloads.
    full_need=int(17.739*GIB)
    credit=P.budget()+P.POLICY['reserve_bytes']-full_need
    available=[int(17.352*GIB)]
    monkeypatch.setattr(P,'written_proof_credit',lambda _:credit)
    monkeypatch.setattr(P.shutil,'disk_usage',lambda _:SimpleNamespace(free=available[0]))
    return c,P,launch,full_need,available


def test_logged_failure_is_unneeded_production_reservation_for_benchmark_only(monkeypatch,tmp_path):
    c,P,launch,full_need,available=accounting(monkeypatch,tmp_path)
    result=P.check_storage(launch)
    assert result['required_bytes']==full_need-c.C.production_bytes()<available[0]
    assert round(result['required_bytes']/GIB,3)==16.981
    assert round(c.C.production_bytes()/GIB,3)==.758
    with pytest.raises(OSError,match=r'Need 17\.739 GiB.*available 17\.352'):
        P.check_storage(launch,production=True)
    assert c.C.POLICY['benchmark_bytes']==16*GIB and c.C.POLICY['source_bytes']==256*2**20
    assert c.C.POLICY['reserve_bytes']==4*GIB


def test_automatic_pipeline_still_reserves_full_production_budget(monkeypatch,tmp_path):
    _,P,launch,full_need,available=accounting(monkeypatch,tmp_path,auto=True)
    with pytest.raises(OSError,match='owned remaining headroom'):P.check_storage(launch)
    available[0]=full_need
    assert P.check_storage(launch)['required_bytes']==full_need


def test_real_production_remains_protected_and_one_byte_short_still_fails(monkeypatch,tmp_path):
    _,P,launch,full_need,available=accounting(monkeypatch,tmp_path)
    needed=P.check_storage(launch)['required_bytes']
    available[0]=needed-1
    with pytest.raises(OSError,match='owned remaining headroom'):P.check_storage(launch)
    available[0]=needed
    assert P.check_storage(launch)['available_bytes']==needed
    with pytest.raises(OSError):P.check_storage(launch,extra=1)
    with pytest.raises(OSError):P.check_storage(launch,production=True)
    available[0]=full_need
    assert P.check_storage(launch,production=True)['required_bytes']==full_need


def test_proof_ceiling_cannot_be_bypassed_by_credit_or_mode(monkeypatch,tmp_path):
    _,P,launch,_,_=accounting(monkeypatch,tmp_path)
    monkeypatch.setattr(P,'used_bytes',lambda p:P.POLICY['benchmark_bytes']+1 if p.name=='probes' else 0)
    with pytest.raises(OSError,match='16-GiB ceiling'):P.check_storage(launch)


def test_new_request_retains_both_full_arms_and_shutdown_reserve():
    c=ctx();old=import_module('part_ev_reciprocal_refinement_v2_sporc.config')
    assert c.C.MINUTES['benchmark']==240 and c.C.POLICY['max_seconds']==225*60
    assert c.C.POLICY['shutdown_margin']==900
    for key in ('benchmark_bytes','source_bytes','reserve_bytes','source_serial_proof_bytes','measured','windows','margin'):
        assert c.C.POLICY[key]==old.POLICY[key]
    assert c.C.COUNTS==old.COUNTS and c.C.recipe()==old.recipe()


@pytest.mark.parametrize('package',['part_ev_measurement_axial_sporc','part_ev_sparse_code_sporc',
    'part_ev_mixed_orthogonal_sporc','part_ev_reciprocal_refinement_sporc','part_ev_reciprocal_v2_fp32_sporc'])
def test_shared_reservation_modes_match_each_declared_port(package,monkeypatch,tmp_path):
    c=import_module(package+'.context').context();P=c.protocol
    bench=P.POLICY['reserve_bytes']+P.POLICY['benchmark_bytes']+P.POLICY['source_bytes']
    free=bench+c.C.production_bytes()//2
    monkeypatch.setattr(P.shutil,'disk_usage',lambda _:SimpleNamespace(free=free))
    launch=dict(output=str(tmp_path),auto_production=False)
    assert P.check_storage(launch)['required_bytes']==bench
    with pytest.raises(OSError):P.check_storage(launch,production=True)
    with pytest.raises(OSError):P.check_storage(dict(launch,auto_production=True))


def test_worker_rechecks_headroom_before_profile_or_independent_bank(monkeypatch,tmp_path):
    c=ctx();R=c.runtime;P=c.protocol;stages=[]
    class Sampler:
        def start(self):return self
        def stop(self):return {}
    monkeypatch.setenv('SLURM_JOB_ID','fixture')
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda _:None)
    monkeypatch.setattr(R,'DEADLINE',float('inf'))
    monkeypatch.setattr(R,'root_call',lambda f,*_:f())
    monkeypatch.setattr(R,'log',lambda event,**row:stages.append(row['phase']))
    def blocked(_):raise OSError('fixture space consumed while queued')
    monkeypatch.setattr(P,'check_storage',blocked)
    monkeypatch.setattr(c.benchmark,'profile',lambda *a:pytest.fail('Expensive profile started'))
    monkeypatch.setattr(c.verification,'independent',lambda *a,**k:pytest.fail('Numerical bank started'))
    spec={k:'fixture' for k in ('content_hash','source_sha256','science_sha256','data_contents_sha256')};spec['environment']={}
    with patch('part_ev_transformer_sporc.diagnostics.HostSampler',Sampler):
        with pytest.raises(OSError,match='space consumed while queued'):
            c.port('benchmark').run(tmp_path,spec,dict(content_hash='fixture'),torch.device('cpu'),0,2,{})
    row=P.checked(tmp_path/'benchmark.json')
    assert not row['complete'] and not row['checks'] and not row['models']
    assert stages==['storage_preflight'] and 'space consumed while queued' in row['error']


@pytest.mark.parametrize('auto',[False,True])
def test_actual_io_probe_uses_declared_mode_with_three_exact_roundtrips(monkeypatch,tmp_path,auto):
    c=ctx();P=c.protocol;R=c.runtime;S=c.restart;out=tmp_path/'run'
    base,model,opt,scaler=R.fresh('candidate',torch.device('cpu'),1,trim=False)
    raw=c.source('fixtures').batch(4,3);xs,y=R.tensors(raw,torch.device('cpu'))
    R.step(base,model,opt,scaler,xs,y,0,1)
    state=c.engine.initial_state();state.update(step=1,successful_updates=1,train_batches_consumed=1,exposure_train={'jets':4})
    tracked=c.source('streams').TrackedIterator
    train=tracked(iter(repeat(raw)));next(train);val=tracked(iter(repeat(raw)))
    loaders={name:SimpleNamespace(generator=torch.Generator().manual_seed(101),_port_tracked=stream)
        for name,stream in (('train',train),('val',val))}
    launch=dict(output=str(out),auto_production=auto)
    monkeypatch.setattr(P,'load_launch',lambda _:launch)
    # Between the benchmark-only and production requirements, with genuine
    # small checkpoint files and the real guard/retention/restore implementations.
    bench=P.POLICY['reserve_bytes']+P.POLICY['benchmark_bytes']+P.POLICY['source_bytes']
    free=bench+c.C.production_bytes()//2
    monkeypatch.setattr(P.shutil,'disk_usage',lambda _:SimpleNamespace(free=free))
    real_check=P.check_storage;calls=[]
    def check(saved,**kwargs):
        calls.append(dict(kwargs));return real_check(saved,**kwargs)
    monkeypatch.setattr(P,'check_storage',check)
    if auto:
        with pytest.raises(RuntimeError,match='OSError:.*owned remaining headroom'):
            c.benchmark.io_probe(base,opt,scaler,state,loaders,out,torch.device('cpu'),0,1)
        assert not (out/'probes/io/restart_index.json').exists()
    else:
        row=c.benchmark.io_probe(base,opt,scaler,state,loaders,out,torch.device('cpu'),0,1)
        assert row['passed'] and row['exact_complete_roundtrip'] and row['strict_whole_model']
        assert len(row['restart_write_samples'])==len(row['restart_load_samples'])==3
        assert len(row['weight_write_samples'])==len(row['weight_load_samples'])==3
        store=c.port('retention').CheckpointStore(out/'probes/io','actual_ddp_io')
        assert store.index()['generation']==3 and len(list((out/'probes/io/restart').glob('*.pt')))==2
        payload=c.port('proofs').load(out,row['state_packet'])
        S.exact_loaded(payload,base,opt,scaler,state,dict(probe='actual_ddp_io'),
            {k:v.generator.get_state() for k,v in loaders.items()},1,
            streams={k:v._port_tracked.witness() for k,v in loaders.items()})
        assert len(calls)==3
    assert all(call.get('production',False) is False for call in calls)
