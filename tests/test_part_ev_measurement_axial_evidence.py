from copy import deepcopy
from pathlib import Path
import pytest
import torch
from part_ev_measurement_axial import verification as V,evidence as E,packets as Q,protocol as P
from part_ev_measurement_axial.benchmark import transaction_probe
from part_ev_measurement_axial.model import build_model,inventory

torch.set_num_threads(2)

@pytest.fixture(scope='module')
def mathematical(tmp_path_factory):
    root=tmp_path_factory.mktemp('axial_independent_math')
    row=V.math_checks(packet_root=root)
    return root,row

def test_independent_raw_values_gradients_and_finite_differences(mathematical):
    root,row=mathematical
    E.validate_math(row,packet_root=root)
    assert row['case_n']==65 and row['gradient_tensors']==595
    assert row['packet']['bytes']<=64*2**20

@pytest.mark.parametrize('kind',['limit','coverage','weights','joint_forged_gradients','inputs'])
def test_resealed_numeric_forgery_cannot_pass(mathematical,kind):
    root,original=mathematical;row=deepcopy(original)
    if kind=='limit':row['checks']['logits']['rtol']=.1
    elif kind=='coverage':row['active'].pop()
    else:
        packet=Q.load(root,row['packet'])
        if kind=='weights':packet['state']['family_identity'].zero_()
        elif kind=='inputs':packet['inputs'][1][:,0,0]+=1
        else:
            name=next(iter(packet['actual_gradients']))
            packet['actual_gradients'][name].zero_();packet['reference_gradients'][name].zero_()
        row['packet']=Q.save(root,f'probes/forged_{kind}.pt',packet,limit=64*2**20)
    with pytest.raises(ValueError):E.validate_math(row,packet_root=root)

def test_complete_fp32_fp64_gradient_bank_independently_reconstructed(tmp_path):
    row=V.active(torch.device('cpu'),packet_root=tmp_path)
    spec={'model_inventories':{'candidate':inventory(build_model())}}
    E.validate_active(row,spec,tmp_path,actual=False)
    with pytest.raises(ValueError,match='GH200'):E.validate_active(row,spec,tmp_path,actual=True)
    with pytest.raises(ValueError,match='CUDA'):V.active(torch.device('cpu'),amp=True)
    assert len(row['active'])==595

def test_io_cursor_uses_all_and_only_the_settling_and_measured_attempts():
    # Include a skipped attempt in each period. Both still consume a batch.
    rows = [dict(attempt=i, skipped=int(i in (4, 240))) for i in range(1, 4221)]
    training = dict(warmup_history=rows[:20], attempts=rows[20:])
    state = dict(step=4220, train_batches_consumed=4220, amp_skipped_steps=2, successful_updates=4218)
    E.validate_io_cursor(state, training)
    for step in (4200, 4219, 4221, 4230):
        with pytest.raises(ValueError, match='Populated I/O'):
            E.validate_io_cursor(dict(state, step=step, train_batches_consumed=step,
                                      successful_updates=step-2), training)
    with pytest.raises(ValueError, match='Populated I/O'):
        E.validate_io_cursor(dict(state, amp_skipped_steps=1, successful_updates=4219), training)
    with pytest.raises(ValueError, match='Complete real-stream'):
        E.validate_io_cursor(state, dict(training, attempts=rows[21:]))


def test_benchmark_overruns_three_hour_request_with_shutdown_reserve(tmp_path):
    spec = dict(content_hash='a'*64, source_sha256='b'*64, science_sha256='c'*64,
                data_contents_sha256='d'*64, environment={})
    launch = dict(content_hash='e'*64)
    row = P.hashed(dict(schema=E.SCHEMA, complete=True, parameters=E.COUNTS, seconds=9901,
                        campaign_sha256=spec['content_hash'], launch_sha256=launch['content_hash'],
                        source_sha256=spec['source_sha256'], science_sha256=spec['science_sha256'],
                        data_contents_sha256=spec['data_contents_sha256'], environment_sha256=P.digest({})))
    with pytest.raises(ValueError, match='benchmark duration'):
        E.validate(row, spec, launch, packet_root=tmp_path)


def test_incomplete_or_green_benchmark_does_not_admit():
    empty={'content_hash':'a'*64,'schema':'part_ev_measurement_axial_v1','complete':True,'passed':True}
    result=E.summarize(empty,{}, {})
    assert result['passed'] is False and result['authorizes_training'] is False
    assert result['failures'] and result['recommendation'] is None

def test_transactions_and_actual_completion_gate_rejection(tmp_path):
    row=transaction_probe(tmp_path)
    assert row['completion_idempotent']
    assert len(row['completion_rejections'])==6 and len(row['evaluation_rejections'])==3
    assert len(row['validation_crash_points'])==5

def test_gradient_unit_boundaries_include_both_axes_and_native_class():
    m=build_model();units={}
    for name,value in m.named_parameters():units.update(Q.gradient_units(name,value))
    assert len(units)==849
    assert 'stages.0.particle.qkv.3.weight:K' in units
    assert 'cls_blocks.1.attn.in_proj_weight:Q' in units
    assert 'stages.7.particle.state_output:head7' in units

def test_raw_checkpoint_execution_evidence_and_tampering(tmp_path):
    from part_ev_measurement_axial import runtime as R
    from part_ev_measurement_axial.precision import linear_inventory
    model=build_model(trim=False)
    shared=Q.save(tmp_path,'probes/numerical_state.pt',{'state':V.weights(model),'geometries':{}},limit=128*2**20)
    row=V.execution(torch.device('cpu'),packet_root=tmp_path,shared_ref=shared)
    spec={'initial_parameter_sha256':{'candidate':R.parameter_digest(model)},
          'linear_inventories':{'candidate':linear_inventory(model)}}
    E.validate_execution(row,spec,tmp_path,actual=False)
    assert not (tmp_path/shared['file']).exists()
    assert row['packet']['bytes']<=128*2**20
    with pytest.raises(ValueError,match='CUDA'):E.validate_execution(row,spec,tmp_path,actual=True)
    raw=Q.load(tmp_path,row['packet']);raw['execution']['roles'][0]['cpu_rng'][0]^=1
    forged=deepcopy(row);forged['packet']=Q.save(tmp_path,'probes/forged_execution.pt',raw,limit=128*2**20)
    with pytest.raises(ValueError):E.validate_execution(forged,spec,tmp_path,actual=False)
    with pytest.raises(ValueError,match='provisional'):Q.extend_numerical_state(tmp_path,row['packet'],{})

def test_structural_gate_reconstructs_raw_wrapped_permutation_domain_witnesses(tmp_path):
    row=V.failures(torch.device('cpu'),packet_root=tmp_path)
    E.validate_failures(row,tmp_path)
    raw=Q.load(tmp_path,row['packet']);raw['permuted']['logits']+=.1
    row['packet']=Q.save(tmp_path,'probes/forged_structure.pt',raw,limit=8*2**20)
    with pytest.raises(ValueError):E.validate_failures(row,tmp_path)

def test_sealed_proof_categories_fail_closed_at_frozen_caps(tmp_path):
    states=tmp_path/'probes/states';states.mkdir(parents=True)
    for i in range(52):(states/(f'{i:064x}'+'.pt')).write_bytes(b'x')
    assert P.proof_storage(tmp_path)['states']['files']==52
    extra=states/(f'{52:064x}'+'.pt');extra.write_bytes(b'x')
    with pytest.raises(ValueError,match='states'):P.proof_storage(tmp_path)
    extra.unlink()
    other=tmp_path/'probes/other.pt'
    with other.open('wb') as stream:stream.truncate(128*2**20+1)
    with pytest.raises(ValueError,match='128 MiB'):P.proof_storage(tmp_path)
