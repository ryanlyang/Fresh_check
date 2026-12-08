"""Independent population, physical audit, scheduler and collective guards."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from part_ev_readouts_sporc.context import Context
from part_ev_readouts_sporc import population as C,preparation as Q
from part_ev_readouts_sporc.artifacts import digest,hashed,write

torch.set_num_threads(1)

def replace_closure(monkeypatch,fn,name,value):
    monkeypatch.setattr(fn.__closure__[fn.__code__.co_freevars.index(name)],'cell_contents',value)


def test_covariance_extrema_are_not_summed_and_populations_are_exact():
    from tests._covariance_fixture import physical
    a=dict(jets=8,method='covariance',health=physical(8));b=deepcopy(a)
    b['health']['trace_max']=1.;b['health']['trace_min']=.25
    c=C.add_counts(a,b)
    assert c['jets']==c['health']['events']==16
    assert c['health']['trace_max']==1. and c['health']['trace_min']==.25
    assert c['health']['neff_min']==c['health']['neff_max']==64.
    for fault in ('missing','population','nonfinite'):
        bad=deepcopy(a)
        if fault=='missing':bad['health'].pop('root_residual_max')
        elif fault=='population':bad['jets']+=1
        else:bad['health']['root_residual_max']=float('nan')
        with pytest.raises((ValueError,KeyError)):C.add_counts(C.empty_counts(),bad)
    with pytest.raises(ValueError):C.add_counts(a,dict(jets=8,method=None,health=None))


@pytest.mark.parametrize('method',('origin','radiation','covariance'))
def test_preparation_executes_native_audit_and_cpu_oracles_without_test_data(tmp_path,monkeypatch,method):
    from importlib import import_module
    fixture=import_module('tests._'+{'origin':'origin_tracking','radiation':'radiation','covariance':'covariance'}[method]+'_fixture')
    ctx=Context(method);quality,inventory,contents,yaml=fixture.input_fixture()
    # Only ROOT reading is replaced. Native validation, mathematical evidence
    # and origin public-source declaration are real. No external dataset opened.
    monkeypatch.setattr(ctx.source('quality'),'run',lambda *a:quality)
    mathematical_evidence=fixture.math_fixture()
    monkeypatch.setattr(ctx.source('verification'),'math_checks',lambda *a,**k:deepcopy(mathematical_evidence))
    row=Q.prepare(ctx,tmp_path,inventory,contents,yaml)
    spec=dict(row,inventory=inventory,data_contents=contents,data_config_sha256=yaml)
    assert Q.validate(ctx,spec,tmp_path)
    if method=='origin':
        assert spec['measurement_contract_sha256']==ctx.source('audit').CONTRACT_SHA256
        assert spec['measurement_audit']['contract']['dataset_geometry_certified'] is False
    bad=deepcopy(spec);bad['cpu_math']['passed']=False
    with pytest.raises(ValueError):Q.validate(ctx,bad,tmp_path)
    file=tmp_path/'input_quality.json';write(file,hashed(dict(quality,observer_restored=False)))
    with pytest.raises(ValueError):Q.validate(ctx,spec,tmp_path)


def test_training_head_error_guard_does_not_enter_root_eval_collectives(monkeypatch):
    import torch.distributed as dist
    from part_ev_readouts_sporc.model import coordinate_head
    head=torch.nn.Linear(2,2);calls=[]
    ctx=SimpleNamespace(runtime=SimpleNamespace(all_call=lambda f,w:calls.append(w) or f()))
    original=head(torch.ones(1,2)).detach()
    coordinate_head(ctx,head)
    monkeypatch.setattr(dist,'is_initialized',lambda:True);monkeypatch.setattr(dist,'get_world_size',lambda:2)
    torch.testing.assert_close(head(torch.ones(1,2)),original,atol=0,rtol=0)
    assert calls==[2]
    head.eval();torch.testing.assert_close(head(torch.ones(1,2)),original,atol=0,rtol=0)
    assert calls==[2]  # Root-only eval peers are in the root_call heartbeat.


def test_scheduler_authenticates_owner_resources_completed_and_raw_job_id(monkeypatch,tmp_path):
    ctx=Context('radiation');S=ctx.submission;P=ctx.protocol
    launch=dict(account='reu-aisocial',auto_production=True,content_hash='a'*64)
    rows=[];last=None
    for phase,job in zip(('prepare','benchmark','summary','dispatch'),('101','102','103','104')):
        dep=None if last is None else ('afterany:' if phase=='summary' else 'afterok:')+last
        row=dict(status='recorded',phase=phase,job=job,request=S.request(tmp_path,launch,phase,dependency=dep),
                 cluster='sporc',launch_sha256=launch['content_hash'])
        row['intent_sha256']=digest({k:row[k] for k in ('phase','request','cluster','launch_sha256')})
        rows.append(row);last=job
    write(tmp_path/'pipeline_submissions.json',rows)
    replace_closure(monkeypatch,S.allocation_identity,'scheduler_user',lambda:'unit-owner')
    replace_closure(monkeypatch,S.authenticate_benchmark,'job_states',lambda jobs:{j:'COMPLETED' for j in jobs})
    text='101|evreadouts_radiation_prepare|unit-owner|reu-aisocial|tier3|COMPLETED|cpu=8\n102|evreadouts_radiation_benchmark|unit-owner|reu-aisocial|tier3|COMPLETED|cpu=8,gres/gpu=2,gres/gpu:a100=2\n'
    replace_closure(monkeypatch,S.allocation_identity,'command',lambda *a,**k:text)
    proof={'scheduler':{'benchmark_job':'102'}}
    assert S.authenticate_benchmark(tmp_path,proof,launch)['benchmark_job']=='102'
    with pytest.raises(ValueError):S.authenticate_benchmark(tmp_path,{'scheduler':{'benchmark_job':'999'}},launch)
    for fault in ('gpu','owner','partition','state','missing'):
        changed=text
        if fault=='gpu':changed=changed.replace('gpu=2','gpu=1').replace('a100=2','a100=1')
        elif fault=='owner':changed=changed.replace('unit-owner','another-user')
        elif fault=='partition':changed=changed.replace('tier3','tigris')
        elif fault=='state':changed=changed.replace('COMPLETED','FAILED')
        else:changed=changed.splitlines()[0]
        replace_closure(monkeypatch,S.allocation_identity,'command',lambda *a,**k:changed)
        with pytest.raises(ValueError):S.authenticate_benchmark(tmp_path,proof,launch)
