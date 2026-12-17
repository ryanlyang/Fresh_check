from copy import deepcopy
from pathlib import Path
import pytest
import torch
from part_ev_mixed_orthogonal import verification as V,evidence as E,packets as Q,protocol as P,runtime as R,health
from part_ev_mixed_orthogonal.model import build_model,inventory
from part_ev_mixed_orthogonal.precision import linear_inventory

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def mathematics(tmp_path_factory):
    root=tmp_path_factory.mktemp('mixed_raw_math');row=V.math_checks(packet_root=root)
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
            packet['directional']['records']=row['core']['directional']
        row['core']['packet']=Q.save(root,'probes/forged_'+kind+'.pt',packet,limit=32*2**20)
    else:
        packet=Q.load(root,row['packet'])
        if kind=='weights':packet['state']['mod.blocks.4.attn.attention.rotating_qk.weight'].zero_()
        elif kind=='geometry':packet['geometry'].add_(.1)
        else:
            name='mod.blocks.4.attn.attention.theta'
            packet['actual_gradients'][name].zero_();packet['reference_gradients'][name].zero_()
        row['packet']=Q.save(root,'probes/forged_'+kind+'.pt',packet,limit=64*2**20)
    with pytest.raises(ValueError):E.validate_math(row,packet_root=root)

def test_raw_fp32_fp64_all459_gradient_units_reconstruct(tmp_path):
    row=V.active(torch.device('cpu'),packet_root=tmp_path)
    E.validate_active(row,{'model_inventories':{'candidate':inventory(build_model())}},tmp_path,actual=False)
    units={}
    for name,p in build_model().named_parameters():units.update(Q.gradient_units(name,p))
    assert len(units)==459
    assert 'mod.blocks.4.attn.attention.theta:theta0' in units
    assert 'mod.blocks.7.attn.attention.state.output:head5' in units
    assert 'mod.blocks.7.attn.attention.state.output:head7' not in units
    with pytest.raises(ValueError,match='CUDA'):V.active(torch.device('cpu'),amp=True)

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
    assert len(raw['first_health']['blocks'])==4
    raw['first_health']['blocks']['4']['Y'].zero_()
    row['packet']=Q.save(tmp_path,'probes/forged_learning.pt',raw,limit=24*2**20)
    with pytest.raises(ValueError):E.validate_learning(row,tmp_path,actual=False)


def test_green_summary_and_incomplete_population_never_admit(tmp_path):
    result=E.summarize({'complete':True,'passed':True},{},{},packet_root=tmp_path)
    assert result['passed'] is False and result['recommendation'] is None and result['failures']
    from part_ev_mixed_orthogonal.benchmark import transaction_probe
    row=transaction_probe(tmp_path)
    from part_ev_mixed_orthogonal.transaction_checks import validate_retention
    validate_retention(row,tmp_path)
    assert len(row['completion_rejections'])==6 and len(row['evaluation_rejections'])==3
    assert len(row['validation_crash_points'])==5
    path=tmp_path/'probes/transactions/before_pointer/restart_index.json'
    pointer=P.checked(path);pointer['latest']['state']['validated_checks']=1
    P.write(path,P.hashed({k:v for k,v in pointer.items() if k!='content_hash'}))
    with pytest.raises(ValueError):validate_retention(row,tmp_path)

def test_sample_health_reconstruction_detects_forged_activity_and_describes_occupancy():
    m,o,s=R.fresh('candidate',torch.device('cpu'),trim=False);v,y=R.tensors(V.fixtures.learning_batch(),torch.device('cpu'))
    row=R.step(m,o,s,v,y,0,amp=False,audit=True);observed=row['diagnostics']
    health.validate(observed);health.compare_observations(observed,deepcopy(observed))
    assert set(observed['blocks'])=={'4','5','6','7'}
    summaries=health.summary(observed,row['transport_statistics'])
    assert all(s['motion_norm']>0 and s['maximum_condition']<=7.001 for s in summaries.values())
    assert all(s['maximum_residual']<2e-6 and s['constant']<5e-5 for s in summaries.values())
    forged=deepcopy(observed);forged['blocks']['4']['Y'][0,0]+=1
    with pytest.raises(ValueError):health.validate(forged)
    forged=deepcopy(observed);forged['blocks']['4']['sample_jets']=[1,0]
    with pytest.raises(ValueError):health.validate(forged)

def test_raw_fake_controller_journals_reconstructed_instead_of_green_flags(tmp_path,monkeypatch):
    from part_ev_mixed_orthogonal.benchmark import submission_probe
    from part_ev_mixed_orthogonal.transaction_checks import validate_submission
    monkeypatch.setattr(P,'verify_snapshot',lambda _: 'c'*64)
    row=submission_probe(tmp_path);validate_submission(row,tmp_path,{'source_sha256':'c'*64})
    path=tmp_path/'probes/controller/unknown/pipeline_submissions.json';unknown=P.read(path)
    unknown[0]['request'].append('forged request')
    P.write(path,unknown)
    with pytest.raises(ValueError):validate_submission(row,tmp_path,{'source_sha256':'c'*64})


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
