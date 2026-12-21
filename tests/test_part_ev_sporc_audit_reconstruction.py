"""Regression for the late A100 audit failures; synthetic evidence only."""
import copy
from importlib import import_module
from types import SimpleNamespace
import pytest
import torch


def context(method):return import_module('part_ev_'+method+'_sporc.context').context()


@pytest.fixture(scope='module')
def axial_pool(tmp_path_factory):
    root=tmp_path_factory.mktemp('axial_complete_three_role_pool')
    c=context('measurement_axial');V=c.source('verification');M=c.source('model');Q=c.source('packets')
    torch.set_num_threads(2);device=torch.device('cpu');amp=V.active(device);refs=[]
    for row in amp['cases']:
        n,seed=row['n'],row['seed'];model=M.build_model(trim=False,checkpointed=False).eval()
        xs=V.values(V.fixtures.batch(2,n,seed=seed),device)
        for t in xs[:3]:t.requires_grad_()
        with torch.autocast('cpu',dtype=torch.float16):
            logits=model.forward_core(*xs,fixed_geometry=row['geometry'])
            objective=(logits*torch.arange(1,11,dtype=logits.dtype)/10).sum()
        objective.backward();row['outputs']['fp16']=logits.detach();row['gradients']['fp16']=V.gradients(model)
        row['input_gradients']['fp16']={name:t.grad.detach().clone() for name,t in zip(('points','features','vectors'),xs[:3])}
        refs.append(Q.save(root,f'probes/three_roles/n{n}_s{seed}.pt',row,limit=48*2**20))
    amp.update(amp=True,cases=refs)
    # This bank supports CPU half emulation explicitly; it is not labelled CUDA.
    amp['forward_cases'],amp['shared_state']=V.forward_bank(device,amp=True,packet_root=root)
    spec=dict(model_inventories={'candidate':M.inventory(M.build_model(trim=False))})
    return c,root,dict(active_amp=amp,active_fp32=dict(amp,amp=False)),spec


def test_axial_complete_amp_pool_reconstruction_canonicalizes_only_mapping(axial_pool):
    c,root,rows,spec=axial_pool
    c.port('evidence').validate_precision_pool(rows,spec,root)
    shared=c.source('packets').load(root,rows['active_amp']['shared_state'])
    assert type(shared['state']) is dict
    assert type(c.model.build_model(trim=False).state_dict()) is not dict
    assert len(rows['active_amp']['forward_cases'])==16 and len(rows['active_amp']['cases'])==3


@pytest.mark.parametrize('damage',['weight','missing_key'])
def test_axial_resealed_wrong_forward_state_still_rejects(axial_pool,damage):
    c,root,rows,spec=axial_pool;Q=c.source('packets');bad=copy.deepcopy(rows)
    shared=copy.deepcopy(Q.load(root,rows['active_amp']['shared_state']))
    name=next(k for k,v in shared['state'].items() if v.is_floating_point())
    if damage=='missing_key':shared['state'].pop(name)
    else:
        flat=shared['state'][name].view(-1)
        flat[0]=torch.nextafter(flat[0],torch.full_like(flat[0],float('inf')))
    ref=Q.save(root,'probes/tampered_'+damage+'.pt',shared,limit=128*2**20)
    bad['active_amp']['shared_state']=ref;bad['active_fp32']['shared_state']=ref
    with pytest.raises(ValueError,match='Exact tensor changed|State key coverage changed'):
        c.port('evidence').validate_precision_pool(bad,spec,root)


def test_audit_context_keeps_failure_and_its_cause():
    E=context('sparse_code').port('evidence')
    with pytest.raises(ValueError,match='sparse/rank0/geometry: ValueError: numerical mismatch') as error:
        with E.audit_context('sparse/rank0/geometry'):raise ValueError('numerical mismatch')
    assert isinstance(error.value.__cause__,ValueError)


def test_reconstruction_failure_precedes_any_timing(tmp_path,monkeypatch):
    c=context('sparse_code');B=c.port('benchmark');E=c.port('evidence');P=c.protocol
    r=SimpleNamespace(DEADLINE=float('inf'),root_call=lambda action,*args:action(),
        gather=lambda row,world:[row,row],all_call=lambda action,world:action(),log=lambda *args,**kwargs:None)
    fake=SimpleNamespace(runtime=r,protocol=P,benchmark=None,C=c.C)
    monkeypatch.setattr(c.port('context'),'context',lambda:fake)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda device:None)
    monkeypatch.setattr(c.port('verification'),'independent',lambda *a,**k:dict(rank=0))
    def reject(*args,**kwargs):raise ValueError('Independent saved geometry rejected before timing')
    monkeypatch.setattr(E,'validate_independent',reject)
    class Sampler:
        def start(self):return self
        def stop(self):return {}
    from part_ev_transformer_sporc import diagnostics
    monkeypatch.setattr(diagnostics,'HostSampler',Sampler)
    monkeypatch.setenv('SLURM_JOB_ID','123')
    with pytest.raises(ValueError,match='before timing'):
        B.run(tmp_path,dict(content_hash='c',source_sha256='s',science_sha256='x',data_contents_sha256='d',environment={}),
            dict(content_hash='l'),torch.device('cpu'),0,2,dict())
    raw=P.checked(tmp_path/'benchmark.json');progress=P.checked(tmp_path/'benchmark_progress.json')
    assert raw['complete'] is False and not raw['models']
    assert progress['stage']=='independent_reconstruction'


def test_saved_a100_sparse_geometry_difference_remains_a_failed_gate():
    c=context('sparse_code');V=c.source('verification');E=c.source('evidence');O=c.source('oracle')
    vectors=V.values(V.fixtures.batch(2,128,seed=4291),torch.device('cpu'))[2]
    raw=O.geometry(vectors).clone();i,j=torch.tril_indices(128,128)
    pair=int(torch.where((i==87)&(j==49))[0][0])
    # Supplied A100 value at this exact public synthetic constituent pair.
    assert float(raw[1,0,pair])==pytest.approx(-.002661667764186859,abs=0,rel=0)
    raw[1,0,pair]=-.002665791427716613
    with pytest.raises(ValueError,match=r'Physical geometry n=128 seed=4291 feature=log_kt jet=1 pair=\(87,49\).*ratio=2\.008375'):
        E.validate_geometry(vectors,raw,context='n=128 seed=4291')


@pytest.mark.parametrize('n,seed',[(3,618),(7,1770),(128,4291)])
def test_cpu_native_geometry_still_uses_original_bounds_and_mass_envelope(n,seed):
    c=context('sparse_code');V=c.source('verification');E=c.source('evidence')
    vectors=V.values(V.fixtures.batch(2,n,seed=seed),torch.device('cpu'))[2]
    raw=V.geometry(vectors);E.validate_geometry(vectors,raw,context=f'n={n} seed={seed}')
    raw[:,3]=100.
    with pytest.raises(ValueError,match='mass arithmetic roundoff envelope'):E.validate_geometry(vectors,raw)


def test_approved_mixed_budget_request_deadline_and_scientific_invariants(tmp_path):
    c=context('mixed_orthogonal');native=c.source('config');S=c.port('submission')
    assert c.C.MINUTES['benchmark']==240 and c.C.POLICY['max_seconds']==13500
    assert c.C.POLICY['shutdown_margin']==900
    assert native.MINUTES['benchmark']==150 and native.POLICY['max_seconds']==8100
    assert c.C.SCIENCE['architecture']==native.SCIENCE and c.C.PARITY==native.PARITY
    assert c.C.POLICY['measured']==native.POLICY['measured']==4200
    request=S.request(tmp_path,dict(account='a',qos='q',python='/existing/python',single_training_allocation=True),'benchmark')
    assert '--time=240' in request and '--gres=gpu:a100:2' in request
    for method,minutes in [('measurement_axial',360),('sparse_code',180),('reciprocal_refinement',135)]:
        assert context(method).C.MINUTES['benchmark']==minutes
