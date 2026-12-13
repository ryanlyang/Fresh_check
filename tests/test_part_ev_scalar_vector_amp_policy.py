"""Numerical-policy software fixtures, never scheduler or allocated-GPU proof."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from part_ev_scalar_vector import amp_policy as A,amp_verification as V
from part_ev_scalar_vector import config as C,verification as M
from part_ev_scalar_vector.model import build_model,inventory
from part_ev_scalar_vector.runtime import parameter_digest

torch.set_num_threads(2)

def identity():
    return dict(profile=A.VERSION,campaign_sha256='a'*64,source_sha256='b'*64,
        science_sha256='c'*64,environment_sha256='d'*64,initial_parameter_sha256='e'*64,
        gpu_sha256='f'*64,platform='cpu_test',rank=0,world_size=1,benchmark_job_id='123',
        objective=A.PROFILE['objective'],loss_scale=1.)

def toy():
    # Small arrays isolate the checker; these do not match the prepared model.
    names=['blocks.0.attention.qkv_s.weight']+[f'fixture_{i}' for i in range(276)]
    entries=[dict(name=n,shape=[6,1] if i==0 else [4],parameters=6 if i==0 else 4,dtype='torch.float32') for i,n in enumerate(names)]
    inputs=dict(ordinary=np.ones((2,3,19),np.float32),momentum=np.ones((2,3,4),np.float32),valid=np.ones((2,3),bool))
    logits={r:np.ones((2,10),dt) for r,dt in [('amp',np.float16),('fp32',np.float32),('fp64',np.float64)]}
    gradients={r:{p['name']:np.ones(p['shape'],dt) for p in entries} for r,dt in [('amp',np.float32),('fp32',np.float32),('fp64',np.float64)]}
    # A small-coordinate failure that remains a valid whole-tensor comparison.
    for role in gradients:gradients[role]['fixture_1'][0]=0
    gradients['amp']['fixture_1'][0]=.002
    fixture=dict(n=3,seed=618,input_sha256=A.input_digest(inputs))
    return identity(),entries,inputs,logits,gradients,fixture

def packet(tmp_path,edit=None):
    data=toy()
    if edit:edit(data)
    ident,entries,inputs,logits,gradients,fixture=data
    proof=A.write_packet(tmp_path,ident,entries,inputs,logits,gradients,fixture)
    return data,proof

def check(tmp_path,data,proof):
    ident,entries,_,_,_,fixture=data
    return A.reconstruct(tmp_path,proof,ident,entries,fixture)

def test_explicit_norm_property_and_original_failure_witness(tmp_path):
    data,proof=packet(tmp_path);row=check(tmp_path,data,proof)
    w=row['comparisons']['amp_to_fp32']['fixture_1']
    assert row['passed'] and w['passed'] and not w['elementwise_passed']
    assert w['elementwise']['maximum_tolerance_ratio']==pytest.approx(2.)
    assert w['elementwise_worst_flat_index']==0 and w['elementwise_failed_elements']==1
    unit=w['units']['whole']
    assert unit['error_l2']==pytest.approx(.002) and unit['limit']==pytest.approx(.001+.01*np.sqrt(3))
    assert row['legacy_elementwise_failures']['amp_to_fp64']==['fixture_1']
    A.validate_case(row,tmp_path,data[0],data[1],data[-1])

def test_large_value_slice_cannot_hide_bad_query():
    ref=np.array([[.1],[.1],[.1],[.1],[1000],[1000]],dtype=np.float32)
    actual=ref.copy();actual[0]+=.01
    w=A.gradient_witness('blocks.0.attention.qkv_s.weight',actual,ref)
    assert w['units']['whole']['passed'] and not w['units']['q']['passed'] and not w['passed']
    assert w['units']['k']['passed'] and w['units']['v']['passed']

def test_whole_tensor_floor_does_not_allow_independent_coordinate_floors():
    ref=np.zeros(10,dtype=np.float32);actual=np.full(10,.0009,dtype=np.float32)
    w=A.gradient_witness('small',actual,ref)
    assert w['elementwise_passed'] and not w['passed']

@pytest.mark.parametrize('fault',['amp_forward','fp32_forward','fp32_gradient','amp_gradient'])
def test_unchanged_forward_and_independent_fp32_bounds_still_block(tmp_path,fault):
    def edit(d):
        if fault=='amp_forward':d[3]['amp'][0,0]+=1
        elif fault=='fp32_forward':d[3]['fp32'][0,0]+=.001
        elif fault=='fp32_gradient':
            # AMP/FP32 agree, but the actual reference is independently wrong.
            d[4]['fp32']['fixture_2'][0]+=.001;d[4]['amp']['fixture_2'][0]+=.001
        else:d[4]['amp']['fixture_2'][0]+=1
    data,proof=packet(tmp_path,edit);row=check(tmp_path,data,proof)
    assert not row['passed'] and row['failures']
    with pytest.raises(ValueError,match='qualification failed'):A.validate_case(row,tmp_path,data[0],data[1],data[-1])

@pytest.mark.parametrize('fault',['nonfinite','missing','shape','dtype','reference_dtype','input','initialization','scale','rank','source','fixture','profile','extra','compressed'])
def test_corrupted_or_resealed_packet_cannot_bypass_raw_reconstruction(tmp_path,fault):
    data,proof=packet(tmp_path);path=tmp_path/proof['file']
    with np.load(path,allow_pickle=False) as raw:arrays={k:raw[k].copy() for k in raw.files}
    header=json.loads(arrays['header'].tobytes())
    if fault=='nonfinite':arrays['amp_000'][0,0]=np.nan
    elif fault=='missing':arrays.pop('amp_000')
    elif fault=='shape':arrays['amp_000']=arrays['amp_000'].ravel()
    elif fault=='dtype':arrays['amp_000']=arrays['amp_000'].astype(np.float16)
    elif fault=='reference_dtype':arrays['fp64_000']=arrays['fp64_000'].astype(np.float32)
    elif fault=='input':arrays['input_ordinary'][0,0,0]+=1
    elif fault in ('initialization','scale','rank','source'):
        key={'initialization':'initial_parameter_sha256','scale':'loss_scale','rank':'rank','source':'source_sha256'}[fault]
        header['binding'][key]='altered'
    elif fault=='fixture':header['fixture']['seed']=1770
    elif fault=='profile':header['profile']['rtol']=1.
    elif fault=='extra':arrays['extra']=np.ones(1)
    arrays['header']=np.frombuffer(json.dumps(header).encode(),dtype=np.uint8)
    with path.open('wb') as out:(np.savez_compressed if fault=='compressed' else np.savez)(out,**arrays)
    proof.update(sha256=A.sha(path),bytes=path.stat().st_size)
    with pytest.raises((ValueError,KeyError)):check(tmp_path,data,proof)

def test_modified_summary_and_material_perturbation_remain_rejected(tmp_path):
    data,proof=packet(tmp_path);row=check(tmp_path,data,proof)
    row['comparisons']['amp_to_fp32']['fixture_1']['units']['whole']['error_l2']=0
    with pytest.raises(ValueError,match='summary disagrees'):A.validate_case(row,tmp_path,data[0],data[1],data[-1])
    # Recompute the file's checksum AND scalar summary after a bad raw gradient.
    path=tmp_path/proof['file']
    with np.load(path,allow_pickle=False) as raw:arrays={k:raw[k].copy() for k in raw.files}
    arrays['amp_001']+=1
    with path.open('wb') as out:np.savez(out,**arrays)
    proof.update(sha256=A.sha(path),bytes=path.stat().st_size);row=check(tmp_path,data,proof)
    row['passed']=True;row['failures']=[]
    with pytest.raises(ValueError):A.validate_case(row,tmp_path,data[0],data[1],data[-1])

def test_hash_path_size_and_exclusive_publication(tmp_path):
    data,proof=packet(tmp_path)
    with pytest.raises(ValueError,match='already exists'):A.write_packet(tmp_path,*data)
    for changed in [dict(proof,sha256='0'*64),dict(proof,bytes=proof['bytes']+1),dict(proof,file='../bad'),dict(proof,bytes=A.PROFILE['max_packet_bytes']+1)]:
        with pytest.raises(ValueError):check(tmp_path,data,changed)
    (tmp_path/proof['file']).unlink()
    with pytest.raises(OSError):check(tmp_path,data,proof)
    with pytest.raises(ValueError):A.owned(tmp_path,'../escape')

def test_same_precision_elementwise_comparator_is_unmodified():
    a=torch.tensor([.002,1.,1.,1.]);b=torch.tensor([0.,1.,1.,1.])
    assert A.gradient_witness('w',a.numpy(),b.numpy())['passed']
    with pytest.raises(ValueError):M.comparison(a,b,.01,.001)

@pytest.fixture(scope='module')
def actual_cpu(tmp_path_factory):
    root=tmp_path_factory.mktemp('actual-cpu-fp16')
    ident=identity();ident['initial_parameter_sha256']=parameter_digest(build_model(trim=False))
    row=M.active(torch.device('cpu'),amp=True,packet_root=root,identity=ident,emulate_cpu=True)
    return root,ident,inventory(build_model(trim=False)),V.fixture_inventory(),row

def test_actual_full_cpu_amp_and_independent_controller_reconstruction(actual_cpu):
    root,ident,entries,fixtures,row=actual_cpu
    assert row['execution']=='cpu_fp16_emulation' and row['passed']
    assert len(row['active_parameters'])==277 and len(row['active_packed_slices'])==72
    assert all(c['legacy_elementwise_failures']['amp_to_fp32'] for c in row['cases'])
    assert sum(c['packet']['bytes'] for c in row['cases'])<C.POLICY['benchmark_bytes']
    # Two independent reads model summary and dispatcher; neither uses green flags.
    for _ in range(2):assert A.validate_active(row,root,ident,entries,fixtures,'cpu_fp16_emulation')==row

@pytest.mark.parametrize('fault',['missing_case','fake_green','policy','inactive','packed_inactive','zero_unit','legacy','fixture','reference','identity','no_root'])
def test_full_evidence_incomplete_forged_or_wrong_authority_rejected(actual_cpu,fault):
    root,ident,entries,fixtures,original=actual_cpu;row=deepcopy(original);ident=deepcopy(ident);fixtures=deepcopy(fixtures)
    if fault=='missing_case':row['cases'].pop()
    elif fault=='fake_green':row={'passed':True,'cases':[]}
    elif fault=='policy':row['profile']='old'
    elif fault=='inactive':row['active_parameters'].pop()
    elif fault=='packed_inactive':row['active_packed_slices'].pop()
    elif fault=='zero_unit':row['cases'][0]['comparisons']['amp_to_fp32']['jet_token']['units']['whole']['error_l2']=0
    elif fault=='legacy':row['cases'][0]['legacy_elementwise_failures']={}
    elif fault=='fixture':fixtures[0]['seed']=7
    elif fault=='reference':entries=deepcopy(entries);entries[0]['shape']=[1]
    elif fault=='identity':ident['benchmark_job_id']='124'
    elif fault=='no_root':root=None
    with pytest.raises((ValueError,KeyError)):A.validate_active(row,root,ident,entries,fixtures,'cpu_fp16_emulation')

def test_cpu_qualification_must_be_explicit(tmp_path):
    with pytest.raises(ValueError,match='explicitly labelled'):V.case(torch.device('cpu'),n=3,seed=618,root=tmp_path,identity=identity())

def test_bound_policy_and_actual_job_rank_are_required():
    spec=dict(amp_gradient_policy=deepcopy(A.PROFILE),resources=dict(gpus=2),content_hash='a'*64,
        source_sha256='b'*64,science_sha256='c'*64,environment={},initial_parameter_sha256=dict(candidate='d'*64))
    gpu=dict(name='CPU controller identity fixture')
    assert A.binding(spec,platform='sporc',rank=1,job_id='123',gpu=gpu)['world_size']==2
    for change in [dict(rank=2,job_id='123'),dict(rank=1,job_id='fake')]:
        with pytest.raises(ValueError):A.binding(spec,platform='sporc',gpu=gpu,**change)
    spec['amp_gradient_policy']['atol']=1.
    with pytest.raises(ValueError):A.binding(spec,platform='sporc',rank=0,job_id='123',gpu=gpu)

def test_revision_does_not_change_science_execution_or_initializer():
    from part_ev_scalar_vector_sporc import config as S
    assert C.SCIENCE['version']=='coupled_scalar_vector_observer_v1'
    assert C.SCHEMA=='part_ev_scalar_vector_v2' and S.SCHEMA=='part_ev_scalar_vector_sporc_v3'
    assert parameter_digest(build_model(trim=False))=='adeb4a1f97e90cad7b46a7d01fe290fca8b14bb639005169d91a3f90412bf680'
    assert C.recipe()['global_batch_size']==512 and C.recipe()['total_steps']==1000000
    assert C.PARITY['amp_forward_rtol']==C.PARITY['amp_forward_atol']==.002
    assert C.PARITY['amp_gradient_rtol']==.01 and C.PARITY['amp_gradient_atol']==.001

@pytest.mark.parametrize('fault',['disconnected','packed_query','complete'])
def test_actual_raw_activity_union_and_packed_slice_requirements(tmp_path,fault):
    rows=[];ident=identity();fixtures=[]
    for n,seed in A.CASES:
        _,entries,inputs,logits,grads,_=toy()
        inputs={k:np.ones((2,n,a.shape[-1]),a.dtype) if k!='valid' else np.ones((2,n),bool) for k,a in inputs.items()}
        if fault=='disconnected':
            for role in grads:grads[role]['fixture_2'].fill(0)
        if fault=='packed_query':
            for role in grads:grads[role]['blocks.0.attention.qkv_s.weight'][:2].fill(0)
        fixture=dict(n=n,seed=seed,input_sha256=A.input_digest(inputs));fixtures.append(fixture)
        proof=A.write_packet(tmp_path,ident,entries,inputs,logits,grads,fixture)
        rows.append(A.reconstruct(tmp_path,proof,ident,entries,fixture))
    assert all(r['passed'] for r in rows)  # Value/norm agreement alone is insufficient.
    result=A.aggregate(rows,'cpu_fixture_only',ident['initial_parameter_sha256'])
    if fault=='complete':A.validate_active(result,tmp_path,ident,entries,fixtures,'cpu_fixture_only')
    else:
        assert not result['passed']
        with pytest.raises(ValueError,match='inactive'):A.validate_active(result,tmp_path,ident,entries,fixtures,'cpu_fixture_only')

def test_old_scalar_only_amp_row_cannot_authorize_new_profile():
    with pytest.raises(ValueError,match='Raw AMP packet root'):
        A.validate_active({'passed':True},None,identity(),[],[],'cpu_fixture_only')

@pytest.mark.parametrize('platform',['tigris','sporc'])
def test_summary_and_production_controller_each_reopen_raw_arrays(actual_cpu,monkeypatch,platform):
    # Isolate controller handoff only: other admission families remain absent,
    # so this test cannot produce an admitted production specification.
    from part_ev_scalar_vector import protocol as T,evidence as TE
    from part_ev_scalar_vector_sporc import protocol as S,evidence as SE
    P,E=(T,TE) if platform=='tigris' else (S,SE)
    root,ident,entries,fixtures,row=actual_cpu
    P.write(root/'benchmark.json',P.hashed(dict(fixture='CPU_controller_handoff_only')))
    P.write(root/'campaign.json',P.hashed(dict(fixture='CPU_controller_handoff_only')))
    P.write(root/'summary.json',P.hashed(dict(passed=True,complete=True)))  # Not trusted.
    monkeypatch.setattr(P,'load_launch',lambda *a,**kw:{})
    monkeypatch.setattr(P,'load',lambda *a,**kw:{})
    calls=[]
    def numerical_only(raw,spec,launch,*,packet_root=None):
        calls.append(packet_root)
        try:A.validate_active(row,packet_root,ident,entries,fixtures,'cpu_fp16_emulation')
        except (ValueError,OSError) as error:return dict(passed=False,failures=[str(error)])
        return dict(passed=False,failures=['Other S3 families deliberately absent in CPU fixture'])
    monkeypatch.setattr(E,'summarize',numerical_only)
    assert not P.review(root)['passed']
    with pytest.raises(ValueError,match='not admitted'):P.production_spec(root)
    path=root/row['cases'][0]['packet']['file'];backup=path.with_suffix('.held')
    path.rename(backup)
    try:
        assert not P.review(root)['passed']
        with pytest.raises(ValueError,match='not admitted'):P.production_spec(root)
    finally:backup.rename(path)
    assert calls==[root]*4

@pytest.mark.parametrize('platform',['tigris','sporc'])
@pytest.mark.parametrize('version',[1,2])
def test_existing_runs_route_to_their_own_authenticated_frozen_worker(tmp_path,monkeypatch,platform,version):
    from part_ev_scalar_vector import protocol as P
    from part_ev_scalar_vector.frozen_route import load
    from scripts import submit_part_ev_scalar_vector as T,submit_part_ev_scalar_vector_sporc as S
    cli=T if platform=='tigris' else S;package='part_ev_scalar_vector'+('_sporc' if platform=='sporc' else '')
    output=tmp_path/'checkpoints'/package/'existing';source=output/'source';worker=source/'scripts'/('run_'+package+'.py')
    worker.parent.mkdir(parents=True);worker.write_text('# immutable older worker fixture\n')
    manifest=P.inventory(source);P.write(output/'source_manifest.json',manifest)
    saved=P.hashed(dict(schema=package+'_v'+str(version),repo=str(tmp_path),output=str(output),platform=platform,
        resources=cli.PLATFORM,python=cli.PLATFORM['python'],account='reu-aisocial',source_sha256=P.digest(manifest),
        science_sha256='historical_rules_not_live_rules',storage_policy='owned_remaining_plus_reserve_v1'))
    P.write(output/'launch.json',saved);assert load(output,platform=platform)==saved
    calls=[]
    monkeypatch.setattr(cli.S,'command',lambda argv,**kw:calls.append((argv,kw)) or 'frozen worker output fixture')
    cli.launch(cli.parse(['--mode','status','--output',str(output)]))
    assert len(calls)==1 and calls[0][0][0]==saved['python'] and calls[0][0][2]==worker
    assert calls[0][1]['env']['PYTHONPATH']==str(source)
    assert P.checked(output/'launch.json')==saved
    worker.write_text('# tampered\n')
    with pytest.raises(ValueError,match='Frozen source'):load(output,platform=platform)

def test_sporc_v3_routes_to_its_frozen_worker(tmp_path,monkeypatch):
    test_existing_runs_route_to_their_own_authenticated_frozen_worker(tmp_path,monkeypatch,'sporc',3)

def test_tigris_does_not_acquire_sporc_v3_authority(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='routing identity'):
        test_existing_runs_route_to_their_own_authenticated_frozen_worker(tmp_path,monkeypatch,'tigris',3)
