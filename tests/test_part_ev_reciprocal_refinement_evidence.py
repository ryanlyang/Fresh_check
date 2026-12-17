from copy import deepcopy
import io
import pytest
import torch
from part_ev_reciprocal_refinement import verification as V,evidence as E,packets as Q,protocol as P,runtime as R,health
from part_ev_reciprocal_refinement.model import build_model,inventory
from part_ev_reciprocal_refinement.precision import linear_inventory

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def mathematics(tmp_path_factory):
    root=tmp_path_factory.mktemp('reciprocal_raw_math');row=V.math_checks(packet_root=root)
    E.validate_math(row,packet_root=root);return root,row

def test_complete_independent_math_raw_forces_higher_gradients(mathematics):
    root,row=mathematics;assert len(row['active'])==147 and row['case_n']==65
    assert row['core']['cases']==42 and row['core']['gradcheck']
    assert row['packet']['bytes']<64*2**20 and row['core']['packet']['bytes']<96*2**20

@pytest.mark.parametrize('kind',['coverage','limits','P','T','scalar','feature_gradient','core_force','core_gradient','core_input','directional'])
def test_resealed_raw_forgery_cannot_admit(mathematics,kind):
    root,original=mathematics;row=deepcopy(original)
    if kind=='coverage':row['active'].pop()
    elif kind=='limits':row['checks']['logits']['atol']=.1
    elif kind=='directional':row['core']['directional'][0]['actual']+=1
    elif kind.startswith('core_'):
        raw=Q.load(root,row['core']['packet']);first=raw['records'][0]
        if kind=='core_force':first['actual_force'].add_(1)
        elif kind=='core_input':first['inputs'][0].add_(1)
        else:first['actual_gradients'][1].add_(1)
        row['core']['packet']=Q.save(root,'probes/forged_'+kind+'.pt',raw,limit=96*2**20)
    else:
        raw=Q.load(root,row['packet'])
        if kind=='feature_gradient':raw['input_gradient'].zero_()
        elif kind=='scalar':raw['actual_gradients']['mod.macros.0.t_raw'].zero_()
        else:raw['state']['mod.macros.0.'+kind].zero_()
        row['packet']=Q.save(root,'probes/forged_'+kind+'.pt',raw,limit=64*2**20)
    with pytest.raises(ValueError):E.validate_math(row,packet_root=root)

def test_raw_all215_gradient_units_and_complete_inputs_reconstruct(tmp_path):
    row=V.active(torch.device('cpu'),packet_root=tmp_path)
    E.validate_active(row,{'model_inventories':{'candidate':inventory(build_model())}},tmp_path,actual=False)
    units={}
    for name,p in build_model().named_parameters():units.update(Q.gradient_units(name,p))
    assert len(units)==215 and 'mod.macros.0.P:head7' in units
    with pytest.raises(ValueError,match='CUDA'):V.active(torch.device('cpu'),amp=True)

def test_raw_checkpoint_and_native_structural_oracle(tmp_path):
    m=build_model(trim=False);ref=Q.save(tmp_path,'probes/numerical_state.pt',dict(state=V.weights(m),geometries={}),limit=128*2**20)
    row=V.execution(torch.device('cpu'),packet_root=tmp_path,shared_ref=ref)
    E.validate_execution(row,dict(initial_parameter_sha256={'candidate':R.parameter_digest(m)},linear_inventories={'candidate':linear_inventory(m)}),tmp_path,actual=False)
    structural=V.failures(torch.device('cpu'),packet_root=tmp_path);E.validate_failures(structural,tmp_path)

def test_raw_learning_health_and_loss_reconstruction(tmp_path):
    _,_,_,row=V.learning(torch.device('cpu'),packet_root=tmp_path);E.validate_learning(row,tmp_path,actual=False)
    raw=Q.load(tmp_path,row['packet']);assert len(raw['first_health']['blocks'])==3
    raw['first_health']['blocks']['0']['steps'][1]['force'].zero_()
    row['packet']=Q.save(tmp_path,'probes/forged_learning.pt',raw,limit=24*2**20)
    with pytest.raises(ValueError):E.validate_learning(row,tmp_path,actual=False)

def test_own_witness_recomputation_stale_params_ids_masks_and_cap():
    m,o,s=R.fresh('candidate',torch.device('cpu'),trim=False);v,y=R.tensors(V.fixtures.learning_batch(),torch.device('cpu'))
    observed=R.step(m,o,s,v,y,0,amp=False,audit=True)['diagnostics']
    health.validate(observed);health.compare_observations(observed,deepcopy(observed));stream=io.BytesIO();torch.save(observed,stream)
    assert stream.tell()<8*2**20
    assert all(sum(r['motion_norms'])>0 for r in health.summary(observed).values())
    for kind in ('force','stale','id','mask','chain'):
        raw=deepcopy(observed);sample=raw['blocks']['0']
        if kind=='force':sample['steps'][0]['force'].add_(1)
        elif kind=='stale':sample['parameters']['T'].mul_(0)
        elif kind=='id':sample['logical_forward']+=1
        elif kind=='mask':sample['valid'].zero_()
        else:raw['blocks']['1']['input'].add_(.1)
        with pytest.raises(ValueError):health.validate(raw)

def test_fake_controller_and_transaction_raw_proofs_reconstruct(tmp_path,monkeypatch):
    from part_ev_reciprocal_refinement.benchmark import submission_probe,transaction_probe
    from part_ev_reciprocal_refinement.transaction_checks import validate_submission,validate_retention
    monkeypatch.setattr(P,'verify_snapshot',lambda _: 'c'*64)
    row=submission_probe(tmp_path);validate_submission(row,tmp_path,{'source_sha256':'c'*64})
    retention=transaction_probe(tmp_path);validate_retention(retention,tmp_path)
    assert len(retention['completion_rejections'])==6 and len(retention['evaluation_rejections'])==3
    summary=E.summarize({'complete':True,'passed':True},{},{},packet_root=tmp_path)
    assert not summary['passed'] and summary['recommendation'] is None

def test_amp_failure_is_not_exempted_or_rescued():
    from part_ev_reciprocal_refinement.force_bank import run_case,CASES
    assert len(CASES)==80 and (2,2409,0.) in CASES
    # Preserve the observed CPU-FP16 limitation as a rejection test, never a
    # successful CUDA-admission claim or an exemption in the actual bank.
    with pytest.raises(ValueError,match='Nonfinite raw numerical evidence'):run_case((2,2409,0.),torch.device('cpu'))
