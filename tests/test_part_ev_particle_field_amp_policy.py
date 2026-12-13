"""Gradient policy arithmetic, raw reconstruction and fail-closed integration."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch

from part_ev_particle_field import amp_policy as A,amp_verification as V,verification as M
from part_ev_particle_field import config as C,protocol as P,evidence as E,forward_policy as F
from part_ev_particle_field.model import build_model,inventory
from part_ev_particle_field.runtime import parameter_digest
from part_ev_particle_field_sporc import config as SC,protocol as SP,evidence as SE

torch.set_num_threads(2)


def identity():
    return dict(profile=A.VERSION,campaign_sha256='a'*64,source_sha256='b'*64,
        science_sha256='c'*64,environment_sha256='d'*64,initial_parameter_sha256='e'*64,
        gpu_sha256='f'*64,platform='cpu_test',rank=0,world_size=1,benchmark_job_id='123',
        objectives=list(A.OBJECTIVES),ce_targets=[0,9],loss_scale=1.)


def toy():
    entries=[dict(name=f'fixture_{i}',shape=[4],parameters=4,dtype='torch.float32') for i in range(227)]
    inputs=dict(ordinary=np.ones((2,3,19),np.float32),momentum=np.ones((2,3,4),np.float32),valid=np.ones((2,3),bool))
    logits={r:np.ones((2,10),dt) for r,dt in [('amp',np.float16),('fp32',np.float32),('fp64',np.float64)]}
    losses={r:np.array(np.log(10),dtype=dt) for r,dt in [('amp',np.float32),('fp32',np.float32),('fp64',np.float64)]}
    gradients={o:{r:{p['name']:np.ones(p['shape'],dt) for p in entries}
        for r,dt in [('amp',np.float32),('fp32',np.float32),('fp64',np.float64)]} for o in A.OBJECTIVES}
    for objective in A.OBJECTIVES:
        for role in A.ROLES:gradients[objective][role]['fixture_1'][0]=0
        gradients[objective]['amp']['fixture_1'][0]=.002
    fixture=dict(n=3,seed=618,input_sha256=A.input_digest(inputs))
    return identity(),entries,inputs,logits,losses,gradients,fixture


def packet(root,edit=None):
    data=toy()
    if edit:edit(data)
    proof=A.write_packet(root,*data)
    return data,proof


def check(root,data,proof):return A.reconstruct(root,proof,data[0],data[1],data[-1])


def test_each_tensor_floor_and_legacy_coordinates_are_different_criteria(tmp_path):
    data,proof=packet(tmp_path);row=check(tmp_path,data,proof)
    assert row['passed']
    for objective in A.OBJECTIVES:
        for reference in ('amp_to_fp32','amp_to_fp64'):
            w=row['comparisons'][objective][reference]['fixture_1']
            assert w['passed'] and not w['elementwise_passed']
            assert w['error_l2']==pytest.approx(.002) and w['limit']==pytest.approx(.001+.01*np.sqrt(3))
            assert w['elementwise']['maximum_tolerance_ratio']==pytest.approx(2.)
            assert row['legacy_elementwise_failures'][objective][reference]==['fixture_1']
    # A norm floor is applied once to the tensor, not independently per coordinate.
    ref=np.zeros(10,np.float32);actual=np.full(10,.0009,np.float32)
    witness=A.gradient_witness('tiny',actual,ref)
    assert witness['elementwise_passed'] and not witness['passed']


@pytest.mark.parametrize('fault',['amp_forward','fp32_forward','fp32_gradient','amp_gradient','ce_gradient','ce_loss'])
def test_original_forward_fp32_reference_and_both_objectives_still_block(tmp_path,fault):
    def edit(d):
        if fault=='amp_forward':d[3]['amp'][0,0]+=.01
        elif fault=='fp32_forward':d[3]['fp32'][0,0]+=.001
        elif fault=='fp32_gradient':
            for role in ('amp','fp32'):d[5]['cotangent'][role]['fixture_2'][0]+=.001
        elif fault=='amp_gradient':d[5]['cotangent']['amp']['fixture_2'][0]+=1
        elif fault=='ce_gradient':d[5]['cross_entropy']['amp']['fixture_2'][0]+=1
        else:d[4]['amp']+=.1
        if fault in ('amp_forward','fp32_forward'):
            # Keep CE internally consistent so this isolates the forward bound.
            for role in A.ROLES:
                logits=d[3][role].astype(np.float64)
                loss=np.mean(np.log(np.exp(logits).sum(-1))-logits[[0,1],[0,9]])
                d[4][role][...]=loss
    data,proof=packet(tmp_path,edit)
    if fault=='ce_loss':
        with pytest.raises(ValueError,match='CE loss'):check(tmp_path,data,proof)
    else:
        row=check(tmp_path,data,proof);assert not row['passed'] and row['failures']
        if fault=='amp_forward':assert 'forward.amp_to_fp32' in row['failures']
        if fault=='ce_gradient':assert 'gradient.cross_entropy.amp_to_fp32.fixture_2' in row['failures']


@pytest.mark.parametrize('fault',['nonfinite','missing_ce','shape','amp_dtype','reference_dtype','input',
    'initialization','scale','rank','source','fixture','profile','targets','extra','compressed'])
def test_resealed_packets_cannot_hide_corruption_or_changed_identity(tmp_path,fault):
    data,proof=packet(tmp_path);path=tmp_path/proof['file']
    with np.load(path,allow_pickle=False) as raw:arrays={k:raw[k].copy() for k in raw.files}
    header=json.loads(arrays['header'].tobytes())
    if fault=='nonfinite':arrays['cotangent_amp_000'][0]=np.nan
    elif fault=='missing_ce':arrays.pop('cross_entropy_amp_000')
    elif fault=='shape':arrays['cotangent_amp_000']=arrays['cotangent_amp_000'][:,None]
    elif fault=='amp_dtype':arrays['cotangent_amp_000']=arrays['cotangent_amp_000'].astype(np.float16)
    elif fault=='reference_dtype':arrays['cross_entropy_fp64_000']=arrays['cross_entropy_fp64_000'].astype(np.float32)
    elif fault=='input':arrays['input_ordinary'][0,0,0]+=1
    elif fault in ('initialization','scale','rank','source'):
        header['binding'][{'initialization':'initial_parameter_sha256','scale':'loss_scale','rank':'rank','source':'source_sha256'}[fault]]='altered'
    elif fault=='fixture':header['fixture']['seed']=1770
    elif fault=='profile':header['profile']['rtol']=1.
    elif fault=='targets':arrays['ce_targets'][0]=1
    elif fault=='extra':arrays['extra']=np.ones(1)
    arrays['header']=np.frombuffer(json.dumps(header).encode(),dtype=np.uint8)
    with path.open('wb') as stream:(np.savez_compressed if fault=='compressed' else np.savez)(stream,**arrays)
    proof.update(sha256=A.sha(path),bytes=path.stat().st_size)
    with pytest.raises(ValueError):check(tmp_path,data,proof)


def test_missing_packets_and_green_scalar_summaries_do_not_admit_v3(tmp_path):
    data,proof=packet(tmp_path);row=check(tmp_path,data,proof)
    (tmp_path/proof['file']).unlink()
    with pytest.raises(OSError):check(tmp_path,data,proof)
    with pytest.raises(ValueError,match='Raw AMP'):A.validate_active(dict(passed=True),None,data[0],data[1],[data[-1]],'cpu_test')
    with pytest.raises(ValueError,match='raw packet'):E.validate_active_numerics({},set(),amp=True)
    with pytest.raises(ValueError,match='raw packet'):M.active(torch.device('cpu'),amp=True)


def test_new_contracts_share_gradient_policy_but_keep_recipe_precision_and_budgets():
    assert C.SCHEMA=='part_ev_particle_field_v3' and SC.SCHEMA=='part_ev_particle_field_sporc_v3'
    assert C.AMP_GRADIENT_POLICY==SC.AMP_GRADIENT_POLICY==A.PROFILE
    assert C.AMP_FORWARD_POLICY==SC.AMP_FORWARD_POLICY==F.PROFILE
    assert P.forward_fixtures()==SP.forward_fixtures()
    assert C.SCIENCE['precision']=='scalar_fp16_field_fp32_geometry_amplitude_fp64_v1'
    assert C.POLICY['benchmark_bytes']==2*2**30 and SC.POLICY['benchmark_bytes']==4*2**30
    assert C.PARITY['amp_forward_rtol']==C.PARITY['amp_forward_atol']==.002
    assert C.PARITY['active_gradient_rtol']==2e-4 and C.PARITY['active_gradient_atol']==2e-5
    assert P.amp_fixtures()==SP.amp_fixtures()==V.fixture_inventory()
    assert C.recipe()['total_steps']==1000000 and C.recipe()['global_batch_size']==512


def test_actual_cpu_packets_cover_227_tensors_two_objectives_and_record_legacy_forward_failure(tmp_path):
    model=build_model(trim=False,checkpointed=False);initial=parameter_digest(model)
    ident=identity();ident['initial_parameter_sha256']=initial
    V.active(torch.device('cpu'),root=tmp_path,identity=ident,emulate_cpu=True)
    summary=tmp_path/Path(A.relative_file(ident,*A.CASES[0])).parent/'summary.json'
    row=json.loads(summary.read_text())
    assert row['passed'] and row['execution']=='cpu_fp16_emulation'
    assert row['initial_parameter_sha256']==initial and row['parameters']==2458763
    for case,fixture in zip(row['cases'],V.fixture_inventory()):
        assert case==A.reconstruct(tmp_path,case['packet'],ident,inventory(model),fixture)
        assert case['packet']['bytes']<A.PROFILE['max_packet_bytes']
        for objective in A.OBJECTIVES:
            for reference in ('amp_to_fp32','amp_to_fp64'):
                assert len(case['comparisons'][objective][reference])==227
                assert all(w['passed'] for w in case['comparisons'][objective][reference].values())
    assert 'amp_to_fp32' in row['cases'][0]['legacy_forward_elementwise_failures']
    assert all(set(names)=={p['name'] for p in inventory(model)} for names in row['active_parameters'].values())
    A.validate_active(row,tmp_path,ident,inventory(model),V.fixture_inventory(),'cpu_fp16_emulation')
    forged=deepcopy(row);forged['cases'][0]['values']['amp_to_fp32']['maximum_tolerance_ratio']=0
    with pytest.raises(ValueError,match='summary disagrees'):
        A.validate_active(forged,tmp_path,ident,inventory(model),V.fixture_inventory(),'cpu_fp16_emulation')
    assert parameter_digest(model)==initial


@pytest.mark.parametrize('platform',['tigris','sporc'])
@pytest.mark.parametrize('schema_version',[1,2,3])
def test_generic_recovery_routes_to_own_frozen_version(tmp_path,platform,schema_version):
    from part_ev_particle_field import frozen_route as F
    package='part_ev_particle_field'+('_sporc' if platform=='sporc' else '')
    resources=C.PLATFORM if platform=='tigris' else SC.PLATFORM
    output=tmp_path/'checkpoints'/package/'fixture';source=output/'source'
    worker=source/'scripts'/('run_'+package+'.py');worker.parent.mkdir(parents=True)
    worker.write_text('# old/new routing fixture only\n')
    P.write(output/'source_manifest.json',P.inventory(source))
    launch=P.hashed(dict(schema=package+f'_v{schema_version}',output=str(output.resolve()),repo=str(tmp_path),
        platform=platform,resources=resources,python=resources['python'],account='fixture',
        source_sha256=P.verify_snapshot(output),storage_policy='owned_remaining_plus_reserve_v1'))
    P.write(output/'launch.json',launch)
    assert F.load(output,platform=platform)==launch
    worker.write_text('# tampered')
    with pytest.raises(ValueError):F.load(output,platform=platform)


@pytest.mark.parametrize('protocol,evidence',[(P,E),(SP,SE)])
def test_summary_and_dispatch_authority_both_supply_raw_packet_root(tmp_path,monkeypatch,protocol,evidence):
    # Labelled call-wiring fixture: it cannot produce a passing admission record.
    class Observed(RuntimeError):pass
    monkeypatch.setattr(protocol,'load_launch',lambda *a,**kw:{'fixture':'not_admission'})
    monkeypatch.setattr(protocol,'load',lambda *a,**kw:{'fixture':'not_admission'})
    monkeypatch.setattr(protocol,'checked',lambda *a,**kw:{'fixture':'not_admission'})
    for name in ('campaign.json','benchmark.json'):(tmp_path/name).write_text('labelled fixture')
    calls=[]
    def observe(row,spec,launch,*,packet_root=None):
        calls.append(packet_root);raise Observed('raw reconstruction entry observed; no qualification')
    monkeypatch.setattr(evidence,'summarize',observe)
    with pytest.raises(Observed):protocol.review(tmp_path)
    with pytest.raises(Observed):protocol.production_spec(tmp_path)
    assert calls==[tmp_path,tmp_path]


def test_policy_changes_are_bound_into_fresh_scientific_identity(monkeypatch):
    original=C.science_hash();changed=deepcopy(A.PROFILE);changed['rtol']=1.
    monkeypatch.setattr(C,'AMP_GRADIENT_POLICY',changed)
    assert C.science_hash()!=original


def test_forward_profile_is_bound_to_science_and_packet_identity(monkeypatch):
    original=C.science_hash();changed=deepcopy(F.PROFILE);changed['rtol']=1.
    monkeypatch.setattr(C,'AMP_FORWARD_POLICY',changed)
    assert C.science_hash()!=original
    spec=dict(amp_gradient_policy=A.PROFILE,amp_forward_policy=changed)
    with pytest.raises(ValueError,match='forward policy'):
        A.binding(spec,platform='sporc',rank=0,job_id='123',gpu={})
