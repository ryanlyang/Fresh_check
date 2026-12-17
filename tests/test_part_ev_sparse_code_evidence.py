from copy import deepcopy
from pathlib import Path
import pytest
import torch
from part_ev_sparse_code import verification as V,evidence as E,packets as Q,protocol as P,runtime as R,health
from part_ev_sparse_code.model import build_model,inventory
from part_ev_sparse_code.precision import linear_inventory

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def mathematics(tmp_path_factory):
    root=tmp_path_factory.mktemp('sparse_raw_math');row=V.math_checks(packet_root=root)
    E.validate_math(row,packet_root=root);return root,row

def test_complete_independent_mathematical_proof(mathematics):
    root,row=mathematics;assert len(row['active'])==293 and row['case_n']==65
    assert row['packet']['bytes']<64*2**20

@pytest.mark.parametrize('kind',['coverage','limits','weights','gradients','geometry','small_inputs','small_gradients','directional'])
def test_resealed_raw_mathematical_forgery_is_rejected(mathematics,kind):
    root,original=mathematics;row=deepcopy(original)
    if kind=='coverage':row['active'].pop()
    elif kind=='limits':row['checks']['logits']['atol']=.1
    elif kind in ('small_inputs','small_gradients','directional'):
        packet=Q.load(root,row['core']['packet'])
        if kind=='small_inputs':packet['records'][0]['inputs'][0].add_(.1)
        elif kind=='small_gradients':packet['records'][0]['actual_gradients'][1].add_(1.)
        else:
            row['core']['directional'][0]['actual']+=1
            packet['smooth']['directional']=row['core']['directional']
        row['core']['packet']=Q.save(root,'probes/forged_'+kind+'.pt',packet,limit=32*2**20)
    else:
        packet=Q.load(root,row['packet'])
        if kind=='weights':packet['state']['mod.blocks.0.coding.raw_dictionary'].zero_()
        elif kind=='geometry':packet['geometry'].add_(.1)
        else:
            name='mod.blocks.0.coding.step_raw'
            packet['actual_gradients'][name].zero_();packet['reference_gradients'][name].zero_()
        row['packet']=Q.save(root,'probes/forged_'+kind+'.pt',packet,limit=64*2**20)
    with pytest.raises(ValueError):E.validate_math(row,packet_root=root)

def test_raw_fp32_fp64_all467_gradient_units_reconstruct(tmp_path):
    row=V.active(torch.device('cpu'),packet_root=tmp_path)
    E.validate_active(row,{'model_inventories':{'candidate':inventory(build_model())}},tmp_path,actual=False)
    units={}
    for name,p in build_model().named_parameters():units.update(Q.gradient_units(name,p))
    assert len(units)==467
    assert 'mod.blocks.0.coding.step_raw:step1' in units
    assert 'mod.blocks.7.attn.attention.state.output:head7' in units
    with pytest.raises(ValueError,match='CUDA'):V.active(torch.device('cpu'),amp=True)

def test_amp_gradient_error_identifies_unit_and_distinguishes_norm_from_maximum():
    name='mod.embed.input_bn.weight'
    ref={k:torch.zeros_like(p) for k,p in build_model().named_parameters()}
    ref[name][0]=3.
    actual=dict(ref);actual[name]=ref[name].clone()
    # Both individual errors are below .031, but their combined L2 exceeds it.
    actual[name][1:3]=.025
    with pytest.raises(ValueError) as error:
        Q.compare_gradients(actual,ref,amp=True,context='n=3 seed=618 fp16_vs_fp32')
    message=str(error.value)
    assert f'unit={name} n=3 seed=618 fp16_vs_fp32' in message
    assert 'l2_error=0.03535' in message and 'limit=0.031' in message
    assert 'reference_l2=3.0' in message and 'max_abs_error=0.025' in message

@pytest.mark.parametrize('n,seed',[(3,618),(7,1770),(128,4291)])
def test_cpu_half_cubic_probe_against_both_references_and_reject_bad_scale(n,seed):
    # Synthetic CPU regression only. This never emits a GH200 proof.
    cpu=torch.device('cpu')
    raw=V.fixtures.batch(2,n,seed=seed);v=V.values(raw,cpu);geo=V.geometry(v[2])
    model=V.nonzero_clone(build_model(trim=False,checkpointed=False),seed).eval()
    with V.fixed_geometry(model,geo),torch.autocast('cpu',dtype=torch.float16):
        logits=model(*v);objective=(logits*torch.arange(1,11,dtype=torch.float32)/10).sum()
    actual,probe=V.fp16_probe_backward(model,objective)
    packet=dict(fp16_probe=probe,gradients=dict(fp16=actual))
    names=set(dict(model.named_parameters()))
    assert probe['scale']==256
    E.validate_probe_scale(packet,names)
    for dtype in (torch.float32,torch.float64):
        ref=V.nonzero_clone(build_model(trim=False,checkpointed=False),seed).to(dtype).eval()
        with V.fixed_geometry(ref,geo):y=ref(*V.values(raw,cpu,dtype))
        (y*torch.arange(1,11,dtype=dtype)/10).sum().backward()
        assert len(Q.compare_gradients(actual,V.gradients(ref),amp=True))==467
        for a,b in zip(logits,y):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
    probe['scale']=1
    with pytest.raises(ValueError,match='probe loss scale'):E.validate_probe_scale(packet,names)
    probe['scale']=256
    probe['scaled']['mod.embed.input_bn.weight'][0]+=1
    with pytest.raises(ValueError,match='unscale mismatch'):E.validate_probe_scale(packet,names)
    del probe['scaled']['mod.embed.input_bn.weight']
    with pytest.raises(ValueError,match='Complete scaled'):E.validate_probe_scale(packet,names)

def test_failed_gradient_keeps_bounded_diagnostics_and_rejects_admission(tmp_path,monkeypatch):
    original=V.gradients
    def altered(model):
        grads=original(model)
        g=grads['mod.embed.input_bn.weight']
        if g.dtype==torch.float32:g[0]+=1
        return grads
    monkeypatch.setattr(V,'gradients',altered)
    with pytest.raises(ValueError,match=r'unit=mod\.embed\.input_bn\.weight n=3 seed=618 fp32_vs_fp64.*n3_s618\.pt'):
        V.active(torch.device('cpu'),packet_root=tmp_path,identity={'fixture':True})
    files=P.checked(tmp_path/'owned_write_index.json')['files']
    ref=files['probes/gradients/n3_s618.pt'];raw=Q.load(tmp_path,ref)
    assert ref['bytes']<=48*2**20 and raw['binding']=={'fixture':True}
    assert 'max_abs_error=' in raw['failure'] and 'l2_error=' not in raw['failure']
    assert len(raw['gradients']['fp32'])==293 and len(Q.load(tmp_path,raw['coding_samples'])['fp32'])==8
    assert len(raw['code_active_set_changes']['fp32'])==8
    spec={'model_inventories':{'candidate':inventory(build_model())}}
    forged=dict(parameters=2327478,gradient_tensors=293,amp=False,active=list(raw['gradients']['fp32']),cases=[ref]*3)
    with pytest.raises(ValueError,match='Failed gradient fixture'):E.validate_active(forged,spec,tmp_path,actual=False)

def test_raw_checkpoint_and_structural_reconstruction(tmp_path):
    m=build_model(trim=False);ref=Q.save(tmp_path,'probes/numerical_state.pt',dict(state=V.weights(m),geometries={}),limit=128*2**20)
    row=V.execution(torch.device('cpu'),packet_root=tmp_path,shared_ref=ref)
    E.validate_execution(row,dict(initial_parameter_sha256={'candidate':R.parameter_digest(m)},linear_inventories={'candidate':linear_inventory(m)}),tmp_path,actual=False)
    structural=V.failures(torch.device('cpu'),packet_root=tmp_path);E.validate_failures(structural,tmp_path)
    with pytest.raises(ValueError):Q.extend_numerical_state(tmp_path,row['packet'],{})

def test_learning_packet_fits_and_raw_initial_feedback_and_loss_reconstruct(tmp_path):
    _,_,_,row=V.learning(torch.device('cpu'),packet_root=tmp_path)
    E.validate_learning(row,tmp_path,actual=False)
    assert row['successful_updates']==16 and row['final_loss']<=.99*row['initial_loss']
    assert row['packet']['bytes']<=24*2**20
    raw=Q.load(tmp_path,row['packet'])
    assert len(raw['first_health']['blocks'])==8
    raw['first_health']['blocks']['0']['c2'].zero_()
    row['packet']=Q.save(tmp_path,'probes/forged_learning.pt',raw,limit=24*2**20)
    with pytest.raises(ValueError):E.validate_learning(row,tmp_path,actual=False)


def test_green_summary_and_incomplete_population_never_admit(tmp_path):
    result=E.summarize({'complete':True,'passed':True},{},{},packet_root=tmp_path)
    assert result['passed'] is False and result['recommendation'] is None and result['failures']
    from part_ev_sparse_code.benchmark import transaction_probe
    row=transaction_probe(tmp_path)
    assert len(row['completion_rejections'])==6 and len(row['evaluation_rejections'])==3
    assert len(row['validation_crash_points'])==5

def test_sample_health_reconstruction_detects_forged_activity_and_describes_occupancy():
    m,o,s=R.fresh('candidate',torch.device('cpu'),trim=False);v,y=R.tensors(V.fixtures.learning_batch(),torch.device('cpu'))
    row=R.step(m,o,s,v,y,0,amp=False,audit=True);observed=row['diagnostics']
    health.validate(observed);health.compare_observations(observed,deepcopy(observed))
    assert set(observed['blocks'])=={str(i) for i in range(8)}
    summaries=health.summary(observed,row['coding_occupancy'])
    assert all(s['feedback_norm']>0 and s['second_revision_norm']>0 for s in summaries.values())
    assert all('c2_used_unused' in s and 'spectral_norm_squared' in s for s in summaries.values())
    forged=deepcopy(observed);forged['blocks']['0']['c2'][0,0]+=1
    with pytest.raises(ValueError):health.validate(forged)
    forged=deepcopy(observed);forged['blocks']['0']['positions'][0,1]+=1
    with pytest.raises(ValueError):health.validate(forged)

def test_fixed_proof_categories_and_nonfinite_state(tmp_path):
    states=tmp_path/'probes/states';states.mkdir(parents=True)
    for i in range(96):(states/(f'{i:064x}'+'.pt')).write_bytes(b'x')
    assert P.proof_storage(tmp_path)['states']['files']==96
    (states/(f'{96:064x}'+'.pt')).write_bytes(b'x')
    with pytest.raises(ValueError,match='states'):P.proof_storage(tmp_path)
    assert R.finite_state({'x':torch.ones(3),'y':[torch.ones(2,dtype=torch.float64),1.]})
    assert not R.finite_state({'x':torch.tensor(float('inf'))})
    assert not R.finite_state([1.,float('nan')])

def test_owned_proof_credit_does_not_count_unknown_or_changed_files(tmp_path):
    ref=Q.save(tmp_path,'probes/indexed.pt',{'a':torch.arange(6)},limit=4096)
    assert P.written_proof_credit(tmp_path)==ref['bytes']
    unknown=tmp_path/'probes/unknown.bin';unknown.write_bytes(b'x'*100)
    assert P.written_proof_credit(tmp_path)==ref['bytes']
    path=tmp_path/ref['file'];path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError):P.written_proof_credit(tmp_path)
    path.unlink();assert P.written_proof_credit(tmp_path)==0

def test_write_reserve_fails_before_publication_without_cleanup(tmp_path,monkeypatch):
    import collections
    Usage=collections.namedtuple('usage','total used free')
    monkeypatch.setattr(P.shutil,'disk_usage',lambda _:Usage(1,1,0))
    unknown=tmp_path/'preserve.txt';unknown.write_text('preserve')
    with pytest.raises(OSError):Q.save(tmp_path,'probes/blocked.pt',{'x':torch.ones(3)},limit=4096)
    assert not (tmp_path/'probes/blocked.pt').exists() and unknown.read_text()=='preserve'
