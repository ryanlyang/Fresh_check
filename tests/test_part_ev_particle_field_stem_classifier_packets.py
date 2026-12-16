"""Raw full-model numerical proofs; CPU is explicit and cannot admit GH200."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from part_ev_particle_field_stem_classifier import amp_policy as A,forward_policy as F,forward_verification as FV,amp_verification as AV
from part_ev_particle_field_stem_classifier import config as C,evidence as E,protocol as P
from part_ev_particle_field_stem_classifier.model import build_model,inventory
from part_ev_particle_field_stem_classifier.runtime import parameter_digest
from part_ev_particle_field import amp_policy as OLD,forward_policy as OF

torch.set_num_threads(2)

def spec():
    model=build_model(trim=False,checkpointed=False)
    linears=sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
    return dict(amp_gradient_policy=A.PROFILE,amp_forward_policy=F.PROFILE,training_precision_profile=C.TRAINING_PRECISION_PROFILE,
        content_hash='a'*64,source_sha256='b'*64,science_sha256=C.science_hash(),environment={'label':'CPU emulation, not GPU'},
        initial_parameter_sha256={'candidate':parameter_digest(model)},linear_inventories={'candidate':linears}),inventory(model)

@pytest.fixture(scope='module')
def forward(tmp_path_factory):
    root=tmp_path_factory.mktemp('stem_forward');s,inv=spec();linears=s['linear_inventories']['candidate']
    identity=F.binding(s,platform='cpu_test',rank=0,job_id='123',gpu={'label':'CPU not GPU'})
    try:row=FV.qualify(torch.device('cpu'),root=root,identity=identity,linears=linears,emulate_cpu=True)
    except ValueError as error:
        assert 'Fresh forward qualification failed' in str(error)
        row=json.loads((root/Path(F.relative_file(identity,*F.CASES[0])).parent/'summary.json').read_text())
        assert not row['passed']
    return root,s,identity,linears,row

def test_prospective_population_raw_reconstruction_and_unchanged_constants(forward):
    root,s,identity,linears,row=forward
    assert F.CASES==tuple((n,k) for n in (1,2,3,7,17,65,97,128) for k in (12409,19081))
    assert row['jets']==32 and row['oracle_jets']==16 and row['execution']=='cpu_fp16_emulation'
    assert F.PROFILE['rtol']==OF.PROFILE['rtol']==.002 and F.PROFILE['atol']==OF.PROFILE['atol']==.002
    assert F.PROFILE['max_packet_bytes']==OF.PROFILE['max_packet_bytes']
    for case in row['cases']:
        assert F.reconstruct(root,case['packet'],identity,case['fixture'],linears)==case
        assert case['values']['amp_to_fp32']['actual_dtype']=='float32'
        assert case['values']['amp_to_fp32']['rtol']==case['values']['amp_to_fp32']['atol']==.002
    if row['passed']:F.validate_qualification(row,root,identity,FV.fixture_inventory(),linears,'cpu_fp16_emulation')
    else:
        with pytest.raises(ValueError):F.validate_qualification(row,root,identity,FV.fixture_inventory(),linears,'cpu_fp16_emulation')
    with pytest.raises(ValueError):F.validate_qualification(row,root,identity,FV.fixture_inventory(),linears,'gh200')
    assert A.PROFILE['rtol']==OLD.PROFILE['rtol']==.01 and A.PROFILE['atol']==OLD.PROFILE['atol']==.001

@pytest.mark.parametrize('fault',['profile','dtype','operand','seed','input','missing_oracle','amp_value','fp32_value','ce','old_schema','amp_round'])
def test_resealed_raw_forward_proof_is_rejected_or_records_bound_failure(forward,tmp_path,fault):
    root,s,identity,linears,row=forward;case=row['cases'][0];fixture=case['fixture']
    with np.load(root/case['packet']['file'],allow_pickle=False) as raw:arrays={k:raw[k].copy() for k in raw.files}
    h=json.loads(arrays['header'].tobytes())
    if fault=='profile':h['profile']['training_precision_profile']['fp32_linear_modules']=['classifier1']
    elif fault=='dtype':h['observations']['precision']['observed_activations']['forward']['embed1']='torch.float16'
    elif fault=='operand':h['observations']['precision']['linear_gemms']['forward']['embed1']={'aten.addmm.default:torch.float16,torch.float16,torch.float16->torch.float32':1}
    elif fault=='seed':h['fixture']['seed']=618
    elif fault=='input':arrays['input_ordinary'][0,0,0]+=.1
    elif fault=='missing_oracle':arrays.pop('logits_fp64')
    elif fault=='ce':arrays['loss_amp']+=.1
    elif fault=='old_schema':
        from part_ev_particle_field_stem.forward_policy import PACKET_SCHEMA
        h['schema']=PACKET_SCHEMA
    elif fault=='amp_round':
        arrays['logits_amp']=arrays['logits_amp'].astype(np.float16)
        arrays['loss_amp']=torch.nn.functional.cross_entropy(torch.from_numpy(arrays['logits_amp']).float(),torch.tensor([0,9])).numpy()
    else:
        role='amp' if fault=='amp_value' else 'fp32';arrays['logits_'+role][0,0]+=.1
        arrays['loss_'+role]=torch.nn.functional.cross_entropy(torch.from_numpy(arrays['logits_'+role]).float(),torch.tensor([0,9])).numpy()
    arrays['header']=np.frombuffer(json.dumps(h).encode(),dtype=np.uint8)
    path=tmp_path/case['packet']['file'];path.parent.mkdir(parents=True)
    with path.open('wb') as stream:np.savez(stream,**arrays)
    packet=dict(file=case['packet']['file'],bytes=path.stat().st_size,sha256=A.sha(path))
    if fault in ('amp_value','fp32_value'):
        changed=F.reconstruct(tmp_path,packet,identity,fixture,linears);assert not changed['passed']
    else:
        with pytest.raises(ValueError):F.reconstruct(tmp_path,packet,identity,fixture,linears)


def test_combined_and_old_packet_namespaces_are_distinct():
    from part_ev_particle_field_stem import amp_policy as stem_amp,forward_policy as stem_forward
    assert len({A.PACKET_SCHEMA,stem_amp.PACKET_SCHEMA,OLD.PACKET_SCHEMA})==3
    assert len({F.PACKET_SCHEMA,stem_forward.PACKET_SCHEMA,OF.PACKET_SCHEMA})==3

@pytest.fixture(scope='module')
def gradients(tmp_path_factory):
    root=tmp_path_factory.mktemp('stem_amp');s,inv=spec()
    identity=A.binding(s,platform='cpu_test',rank=0,job_id='123',gpu={'label':'CPU not GPU'})
    cases=[AV.case(torch.device('cpu'),n=n,seed=k,root=root,identity=identity,emulate_cpu=True) for n,k in A.CASES]
    return root,s,inv,identity,A.aggregate(cases,'cpu_fp16_emulation',identity['initial_parameter_sha256'])

def test_full_cotangent_ce_parameter_banks_and_raw_reconstruction(gradients):
    root,s,inv,identity,row=gradients
    assert row['gradient_tensors']==227 and row['parameters']==2458763
    for case in row['cases']:
        assert case==A.reconstruct(root,case['packet'],identity,inv,case['fixture'])
        for objective in A.OBJECTIVES:
            assert all(len(case['comparisons'][objective][role])==227 for role in ('amp_to_fp32','amp_to_fp64','fp32_to_fp64'))
    if row['passed']:A.validate_active(row,root,identity,inv,AV.fixture_inventory(),'cpu_fp16_emulation')
    else:
        with pytest.raises(ValueError):A.validate_active(row,root,identity,inv,AV.fixture_inventory(),'cpu_fp16_emulation')
    assert row['execution']=='cpu_fp16_emulation'

def test_original_sporc_and_missing_profile_authorities_rejected():
    s,inv=spec()
    with pytest.raises(ValueError,match='SPORC'):A.binding(s,platform='sporc',rank=0,job_id='123',gpu={})
    wrong=deepcopy(s);wrong.pop('training_precision_profile')
    with pytest.raises(ValueError,match='stem precision'):A.binding(wrong,platform='tigris',rank=0,job_id='123',gpu={})
    wrong=deepcopy(s);wrong.update(amp_gradient_policy=OLD.PROFILE,amp_forward_policy=OF.PROFILE)
    with pytest.raises(ValueError):A.binding(wrong,platform='tigris',rank=0,job_id='123',gpu={})
    assert C.SCHEMA!=__import__('part_ev_particle_field.config',fromlist=['SCHEMA']).SCHEMA

def test_missing_raw_root_and_forged_green_forward_summary_block(forward):
    root,s,identity,linears,row=forward
    with pytest.raises(ValueError):F.validate_qualification({'passed':True},None,identity,FV.fixture_inventory(),linears,'gh200')
    forged=deepcopy(row);forged['cases'][0]['values']['amp_to_fp32']['maximum_tolerance_ratio']=-1;forged['passed']=True
    with pytest.raises(ValueError):F.validate_qualification(forged,root,identity,FV.fixture_inventory(),linears,'gh200')
