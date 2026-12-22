"""Regression checks for the supplied A100 failures; synthetic data only."""
import copy
from importlib import import_module
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from scripts import diagnose_part_ev_transformer_sporc_precision as D

METHODS=('mixed_orthogonal','reciprocal_refinement')
ROOT=Path(__file__).resolve().parents[1]

def module(method,name):return import_module('part_ev_'+method+'.'+name)
def port(method):return import_module('part_ev_'+method+'_sporc.context').context()

@pytest.mark.parametrize('ratio,error',[(1.0450644152323123,.029147849640878784),(1.0334141256843263,.01741127822395616)])
def test_reported_remote_failures_remain_failures(ratio,error):
    ref=torch.tensor([(error/ratio-.001)/.01],dtype=torch.float64)
    row=D.compare(ref+error,ref,rtol=.01,atol=.001,norm=True)
    assert not row['passed'] and row['maximum_tolerance_ratio']==pytest.approx(ratio)
    json.dumps(row,allow_nan=False)

@pytest.mark.parametrize('method',METHODS)
def test_named_error_retains_bound_and_case(method):
    Q=module(method,'packets');count=293 if method=='mixed_orthogonal' else 147
    ref={f'unit{i}':torch.ones(1) for i in range(count)};actual=copy.deepcopy(ref)
    actual['unit2']+=.1
    with pytest.raises(ValueError,match='Gradient unit=unit2 n=3 seed=618.*l2_error=.*limit='):
        Q.compare_gradients(actual,ref,amp=True,context='n=3 seed=618')
    Q.compare_gradients(ref,ref,amp=True)

@pytest.mark.parametrize('method',METHODS)
def test_failure_fixture_is_saved_but_cannot_admit(method,tmp_path,monkeypatch):
    torch.set_num_threads(2);V=module(method,'verification');Q=module(method,'packets');E=module(method,'evidence');M=module(method,'model')
    def fail(*args,**kwargs):raise ValueError('deliberate rejected numerical witness')
    monkeypatch.setattr(Q,'compare_gradients',fail)
    with pytest.raises(ValueError,match='n=3 seed=618.*failed fixture='):
        V.active(torch.device('cpu'),packet_root=tmp_path)
    P=module(method,'protocol');index=P.checked(tmp_path/'owned_write_index.json')
    ref=index['files']['probes/gradients/n3_s618.pt'];raw=Q.load(tmp_path,ref)
    assert raw['failure'] and set(raw['gradients'])=={'fp32','fp64'}
    assert raw['operator_samples']['file']=='probes/math/operators_n3_s618.pt'
    model=M.build_model(trim=False);names=[dict(name=n) for n,_ in model.named_parameters()]
    row=dict(execution='cpu',parameters=sum(p.numel() for p in model.parameters()),gradient_tensors=len(names),
        active=[p['name'] for p in names],amp=False,cases=[ref]*3)
    with pytest.raises(ValueError,match='Failed numerical fixture cannot admit'):
        E.validate_active(row,dict(model_inventories={'candidate':names}),tmp_path,actual=False)

@pytest.mark.parametrize('method',METHODS)
def test_scaled_backward_keeps_forward_and_observation_hooks_do_not_change_gradients(method):
    torch.set_num_threads(2);M=module(method,'model');V=module(method,'verification')
    before=torch.get_rng_state().clone()
    a=D.run_role(M,V,'candidate',3,618,'fp16',1,torch.device('cpu'))
    b=D.run_role(M,V,'candidate',3,618,'fp16',1,torch.device('cpu'),instrument=False)
    c=D.run_role(M,V,'candidate',3,618,'fp16',256,torch.device('cpu'))
    assert torch.equal(a['logits'],b['logits']) and torch.equal(a['logits'],c['logits'])
    assert a['initial_sha256']==c['initial_sha256']
    assert a['traces'] and all('cotangent' in r for r in a['traces'].values())
    for k in a['gradients']:assert torch.equal(a['gradients'][k],b['gradients'][k])
    assert torch.equal(before,torch.get_rng_state())

def test_diagnostic_collects_all_units_and_never_makes_nonfinite_json():
    Q=SimpleNamespace(gradient_units=lambda n,v:{n:v})
    parity=dict(amp_gradient_rtol=.01,amp_gradient_atol=.001)
    a={'x':torch.ones(2),'y':torch.ones(2)*float('inf')};b={k:torch.zeros(2) for k in a}
    row=D.gradient_report(a,b,Q,parity,amp=True)
    assert row['failed_units']==['x','y'];json.dumps(row,allow_nan=False)

def test_forward_bank_observer_restores_original_comparator_even_on_failure(tmp_path):
    def close(*args,**kwargs):raise AssertionError('Original would reject')
    Q=SimpleNamespace(close=close)
    def bank(*args,**kwargs):
        Q.close(torch.ones(1),torch.zeros(1),rtol=.002,atol=.002,norm=True)
        raise RuntimeError('non-numerical failure stays fatal')
    with pytest.raises(RuntimeError,match='non-numerical'):
        D.forward_bank(SimpleNamespace(forward_bank=bank),Q,torch.device('cpu'),tmp_path)
    assert Q.close is close

def test_benchmark_progress_survives_error_and_is_not_admission(tmp_path,monkeypatch):
    c=port('sparse_code');B=c.port('benchmark');P=c.protocol;E=c.port('evidence')
    r=SimpleNamespace(DEADLINE=float('inf'),root_call=lambda action,*args:action(),gather=lambda row,world:[row]*world)
    logs=[];r.log=lambda stage,**row:logs.append((stage,row))
    fake=SimpleNamespace(runtime=r,protocol=P,benchmark=None,C=c.C)
    monkeypatch.setattr(c.port('context'),'context',lambda:fake)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda device:None)
    def fail(*a,**kw):raise ValueError('intentional independent failure')
    monkeypatch.setattr(c.port('verification'),'independent',fail)
    class Sampler:
        def start(self):return self
        def stop(self):return {}
    monkeypatch.setattr(import_module('part_ev_transformer_sporc.diagnostics'),'HostSampler',Sampler)
    monkeypatch.setenv('SLURM_JOB_ID','123')
    spec=dict(content_hash='campaign',source_sha256='source',science_sha256='science',data_contents_sha256='data',environment={})
    with pytest.raises(ValueError,match='intentional independent failure'):
        B.run(tmp_path,spec,{'content_hash':'launch'},torch.device('cpu'),0,2,{})
    progress=P.checked(tmp_path/'benchmark_progress.json');raw=P.checked(tmp_path/'benchmark.json')
    assert progress['stage']=='independent' and progress['authorizes_training'] is False
    assert raw['complete'] is False and 'intentional' in raw['error'] and logs
    with pytest.raises(ValueError,match='Incomplete actual SPORC benchmark'):
        E.validate(raw,spec,{'content_hash':'launch'})

def test_axial_longer_allocation_preserves_work_and_other_requests():
    for method,minutes in (('measurement_axial',360),('sparse_code',180),('mixed_orthogonal',240),('reciprocal_refinement',135)):
        c=port(method);native=c.source('config')
        assert c.C.MINUTES['benchmark']==minutes and c.C.POLICY['max_seconds']==minutes*60-900
        for field in ('warmup','measured','windows','fixed_warmup','fixed_steps','validation_events','margin','shutdown_margin'):
            assert c.C.POLICY[field]==native.POLICY[field]
        assert c.C.PARITY==native.PARITY
        expected=dict(native.AMP_GRADIENT_POLICY)
        if method=='mixed_orthogonal':expected.update(version='mixed_cayley_A100_scaled_probe_v2',fp16_probe_loss_scale=256)
        assert c.C.AMP_GRADIENT_POLICY==expected
        request=c.port('submission').request(Path('/fresh'),dict(account='a',qos='q',python='/existing'), 'benchmark')
        assert '--time='+str(minutes) in request

def fixture_campaign(tmp_path,method):
    c=port(method);P=c.protocol;campaign=tmp_path/'campaign';source=campaign/'source';source.mkdir(parents=True)
    for package in P.SOURCE_PACKAGES:
        for old in (ROOT/package).rglob('*.py'):
            new=source/old.relative_to(ROOT);new.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,new)
    manifest=D.inventory(source);D.write(campaign/'source_manifest.json',manifest)
    launch=dict(schema=c.C.SCHEMA,source_sha256=D.digest(manifest),science_sha256=c.C.science_hash(),output=str(campaign.resolve()),python=sys.executable)
    launch=dict(launch,content_hash=D.digest(launch));D.write(campaign/'launch.json',launch)
    spec=dict(schema=c.C.SCHEMA,source_sha256=launch['source_sha256'],science_sha256=launch['science_sha256'],launch_sha256=launch['content_hash'],authorizes_training=False)
    D.write(campaign/'campaign.json',dict(spec,content_hash=D.digest(spec)))
    return campaign,manifest

@pytest.mark.parametrize('method',METHODS)
def test_complete_diagnostic_isolated_from_repo_and_original_unchanged(method,tmp_path):
    campaign,manifest=fixture_campaign(tmp_path,method);out=tmp_path/'diagnostic'
    run=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/diagnose_part_ev_transformer_sporc_precision.py'),
        '--campaign',str(campaign),'--output',str(out),'--device','cpu'],cwd=tmp_path,capture_output=True,text=True,timeout=180)
    assert run.returncode==0,run.stdout+run.stderr
    report=D.read(out/'report.json')
    assert report['complete'] and report['authorizes_training'] is False and report['production_precision_changed'] is False
    assert len(report['cases'])==6 and len(list(out.glob('candidate_*.pt')))==3
    assert report['device']=='CPU_FP16_EMULATION_NOT_GPU_ADMISSION'
    assert 'skipped' in report['forward_bank']
    assert D.inventory(campaign/'source')==manifest
    for ref in [r['raw'] for r in report['cases'].values()]:assert D.sha(out/ref['file'])==ref['sha256']
    again=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/diagnose_part_ev_transformer_sporc_precision.py'),
        '--campaign',str(campaign),'--output',str(out),'--device','cpu'],cwd=tmp_path,capture_output=True,text=True,timeout=20)
    assert again.returncode!=0 and 'fresh diagnostic output' in again.stderr
