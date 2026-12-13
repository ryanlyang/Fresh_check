"""Approved forward norms, immutable raw proofs and prospective admission."""
from copy import deepcopy
import json
import math
from pathlib import Path
import zipfile
import numpy as np
import pytest
import torch
from part_ev_particle_field import forward_policy as F,forward_verification as V,amp_policy as A
from part_ev_particle_field import evidence as E,protocol as P,config as C
from part_ev_particle_field_sporc import evidence as SE,protocol as SP
from part_ev_particle_field.model import build_model
from part_ev_particle_field.runtime import parameter_digest

torch.set_num_threads(2)


def test_norm_has_one_floor_per_jet_and_is_neither_old_elementwise_nor_batch_norm():
    a=np.full((2,10),.001,np.float16);b=np.zeros((2,10),np.float32)
    row=F.logit_witness(a,b)
    assert row['elementwise_passed'] and not row['passed']
    a=np.ones((2,10),np.float16);b=np.ones((2,10),np.float64);a[0,0]+=.005
    row=F.logit_witness(a,b)
    assert row['passed'] and not row['elementwise_passed']
    a=np.zeros((2,10),np.float16);b=np.zeros((2,10),np.float32)
    a[0]=.001;a[1]=b[1]=100
    row=F.logit_witness(a,b)
    assert not row['passed'] and not row['per_jet'][0]['passed'] and row['per_jet'][1]['passed']
    assert row['per_jet'][0]['error_l2']==pytest.approx(math.sqrt(10)*float(a[0,0]))


@pytest.mark.parametrize('fault',['nonfinite','shape','amp_dtype','reference_dtype'])
def test_logit_layout_and_finiteness_remain_mandatory(fault):
    a=np.ones((2,10),np.float16);b=np.ones((2,10),np.float32)
    if fault=='nonfinite':a[0,0]=np.inf
    elif fault=='shape':a=a[:1];b=b[:1]
    elif fault=='amp_dtype':a=a.astype(np.float32)
    else:b=b.astype(np.float16)
    with pytest.raises(ValueError):F.logit_witness(a,b)


@pytest.fixture(scope='module')
def actual(tmp_path_factory):
    root=tmp_path_factory.mktemp('fresh_forward_v3')
    model=build_model(seed=101,trim=False,checkpointed=False)
    linears=sorted(n for n,m in model.named_modules() if isinstance(m,(torch.nn.Linear,torch.nn.Conv1d)))
    spec=dict(amp_gradient_policy=A.PROFILE,amp_forward_policy=F.PROFILE,content_hash='a'*64,
        source_sha256='b'*64,science_sha256='c'*64,environment={'label':'CPU emulation only'},
        initial_parameter_sha256={'candidate':parameter_digest(model)},linear_inventories={'candidate':linears})
    identity=F.binding(spec,platform='cpu_test',rank=0,job_id='123',gpu={'label':'CPU emulation only'})
    before=F.native_backend()
    try:row=V.qualify(torch.device('cpu'),root=root,identity=identity,linears=linears,emulate_cpu=True)
    except ValueError as error:
        # A frozen numerical failure is an admissible test outcome, never a reason to retune.
        assert 'Fresh forward qualification failed' in str(error)
        row=json.loads((root/Path(F.relative_file(identity,*F.CASES[0])).parent/'summary.json').read_text())
        assert not row['passed']
    assert F.native_backend()==before and parameter_digest(model)==identity['initial_parameter_sha256']
    assert all(p.grad is None for p in model.parameters())
    return root,row,identity,linears,spec


def test_complete_fresh_cpu_population_reconstructs_and_has_no_hardware_authority(actual):
    root,row,identity,linears,_=actual
    assert row['execution']=='cpu_fp16_emulation' and row['jets']==32 and row['oracle_jets']==16
    assert [(c['fixture']['n'],c['fixture']['seed']) for c in row['cases']]==list(F.CASES)
    assert len(row['cases'])==16 and F.PROFILE['model_seed']==101
    for c in row['cases']:
        assert c==F.reconstruct(root,c['packet'],identity,c['fixture'],linears)
        assert ('amp_to_fp64' in c['values'])==(c['fixture']['n'] in (1,2,3,7))
        assert c['values']['amp_to_fp32']['rtol']==c['values']['amp_to_fp32']['atol']==.002
        for key,w in c['cross_entropy_losses'].items():
            assert (w['rtol'],w['atol'])==((2e-5,2e-6) if key=='fp32_to_fp64' else (.002,.002))
    assert sum(c['packet']['bytes'] for c in row['cases'])<F.PROFILE['max_rank_bytes']
    if row['passed']:
        assert F.validate_qualification(row,root,identity,V.fixture_inventory(),linears,'cpu_fp16_emulation')==row
    else:
        with pytest.raises(ValueError,match='production remains blocked'):
            F.validate_qualification(row,root,identity,V.fixture_inventory(),linears,'cpu_fp16_emulation')
    with pytest.raises(ValueError):F.validate_qualification(row,root,identity,V.fixture_inventory(),linears,'actual_A100_local')


@pytest.mark.parametrize('fault',['input','seed','policy','backend','precision','missing_oracle','dtype','extra','compressed','duplicate','nonfinite','ce','fp32_forward','amp_forward','source'])
def test_resealed_raw_fresh_proofs_reject_or_retain_substantive_failure(actual,tmp_path,fault):
    root,row,identity,linears,_=actual;c=row['cases'][0];fixture=c['fixture']
    with np.load(root/c['packet']['file'],allow_pickle=False) as raw:arrays={k:raw[k].copy() for k in raw.files}
    header=json.loads(arrays['header'].tobytes())
    if fault=='input':arrays['input_ordinary'][0,0,0]+=1
    elif fault=='seed':header['fixture']['seed']=618
    elif fault=='policy':header['profile']['rtol']=1.
    elif fault=='backend':header['observations']['backend_before']['allow_fp16_reduced_precision_reduction']=False
    elif fault=='precision':header['observations']['precision']['observed_activations']['forward'].pop('embed1')
    elif fault=='missing_oracle':arrays.pop('logits_fp64')
    elif fault=='dtype':arrays['logits_amp']=arrays['logits_amp'].astype(np.float32)
    elif fault=='extra':arrays['extra']=np.ones(1)
    elif fault=='nonfinite':arrays['logits_amp'][0,0]=np.nan
    elif fault=='ce':arrays['loss_amp']+=.1
    elif fault=='source':header['binding']['source_sha256']='f'*64
    elif fault in ('fp32_forward','amp_forward'):
        role='fp32' if fault=='fp32_forward' else 'amp';arrays['logits_'+role][0,0]+=.1
        z=torch.from_numpy(arrays['logits_'+role]);arrays['loss_'+role]=torch.nn.functional.cross_entropy(z.float(),torch.tensor([0,9])).numpy()
    arrays['header']=np.frombuffer(json.dumps(header).encode(),np.uint8)
    path=tmp_path/c['packet']['file'];path.parent.mkdir(parents=True)
    with path.open('wb') as stream:(np.savez_compressed if fault=='compressed' else np.savez)(stream,**arrays)
    if fault=='duplicate':
        with zipfile.ZipFile(path,'a') as archive:
            with pytest.warns(UserWarning):archive.writestr('header.npy',b'forged')
    packet=dict(file=c['packet']['file'],bytes=path.stat().st_size,sha256=A.sha(path))
    if fault in ('fp32_forward','amp_forward'):
        changed=F.reconstruct(tmp_path,packet,identity,fixture,linears)
        assert not changed['passed']
        assert ('forward.fp32_to_fp64' if fault=='fp32_forward' else 'forward.amp_to_fp32') in changed['failures']
    else:
        with pytest.raises(ValueError):F.reconstruct(tmp_path,packet,identity,fixture,linears)


def test_missing_green_or_relabelled_summaries_cannot_admit(actual):
    root,row,identity,linears,_=actual
    with pytest.raises(ValueError,match='Raw fresh-forward'):
        F.validate_qualification({'passed':True},None,identity,V.fixture_inventory(),linears,'gh200')
    for edit in ('remove','witness','repeat','fixture'):
        forged=deepcopy(row)
        if edit=='remove':forged['cases'].pop()
        elif edit=='witness':forged['cases'][0]['values']['amp_to_fp32']['maximum_tolerance_ratio']=-1
        elif edit=='repeat':forged['cases'][1]=forged['cases'][0]
        else:forged['cases'][0]['fixture']['seed']=618
        forged['passed']=True
        with pytest.raises(ValueError):F.validate_qualification(forged,root,identity,V.fixture_inventory(),linears,'gh200')


def test_numerical_failure_retains_complete_raw_population_and_blocks_admission(actual,tmp_path,monkeypatch):
    import shutil
    root,row,identity,linears,_=actual;packets={}
    for c in row['cases']:
        path=tmp_path/c['packet']['file'];path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/c['packet']['file'],path)
        packets[(c['fixture']['n'],c['fixture']['seed'])]=deepcopy(c['packet'])
    first=row['cases'][0];path=tmp_path/first['packet']['file']
    with np.load(path,allow_pickle=False) as raw:arrays={k:raw[k].copy() for k in raw.files}
    # Deliberately corrupt one native output and keep its CE internally consistent.
    arrays['logits_amp'][0,0]+=.1
    arrays['loss_amp']=torch.nn.functional.cross_entropy(torch.from_numpy(arrays['logits_amp']).float(),torch.tensor([0,9])).numpy()
    with path.open('wb') as stream:np.savez(stream,**arrays)
    packets[F.CASES[0]].update(bytes=path.stat().st_size,sha256=A.sha(path))
    fixtures={(f['n'],f['seed']):f for f in V.fixture_inventory()};calls=[]
    def read_case(device,*,n,seed,root,identity,linears,emulate_cpu=False):
        calls.append((n,seed));return F.reconstruct(root,packets[(n,seed)],identity,fixtures[(n,seed)],linears)
    monkeypatch.setattr(V,'case',read_case)
    with pytest.raises(ValueError,match='do not retune frozen constants'):
        V.qualify(torch.device('cpu'),root=tmp_path,identity=identity,linears=linears,emulate_cpu=True)
    assert calls==list(F.CASES)
    summary=tmp_path/Path(F.relative_file(identity,*F.CASES[0])).parent/'summary.json'
    failed=json.loads(summary.read_text())
    assert not failed['passed'] and len(failed['cases'])==16
    assert 'forward.amp_to_fp32' in failed['cases'][0]['failures']
    with pytest.raises(ValueError,match='production remains blocked'):
        F.validate_qualification(failed,tmp_path,identity,V.fixture_inventory(),linears,'cpu_fp16_emulation')


@pytest.mark.parametrize('module,platform',[(E,'tigris'),(SE,'sporc')])
def test_both_admission_validators_call_fresh_raw_reconstruction(actual,monkeypatch,module,platform):
    root,row,identity,linears,spec=actual
    class Observed(RuntimeError):pass
    calls=[]
    def observed(*args):calls.append(args);raise Observed('raw gate called')
    monkeypatch.setattr(F,'validate_qualification',observed)
    if platform=='tigris':
        monkeypatch.setattr(E,'validate_math',lambda *a,**kw:None)
        checks={k:{'passed':True} for k in E.CHECKS};checks['forward_qualification']=row
    else:
        monkeypatch.setattr(SE.M,'validate_math',lambda *a,**kw:None)
        checks={k:[] for k in SE.CHECKS}
        proof=dict(rank=0,device='NVIDIA A100',checks={k:{} for k in ('forward_qualification','math','active_fp32','active_amp','execution','failures')})
        proof['checks']['forward_qualification']=row
        checks['independent']=[proof,dict(proof,rank=1)]
    spec=deepcopy(spec);spec['model_inventories']={'candidate':[{'name':str(i)} for i in range(227)]}
    spec['forward_qualification_fixtures']=V.fixture_inventory()
    with pytest.raises(Observed):module.validate_checks(checks,spec,packet_root=root,job_id='123',gpu={})
    assert len(calls)==1 and calls[0][0] is row and calls[0][1]==root
    assert calls[0][-1]==('gh200' if platform=='tigris' else 'actual_A100_local')


def test_backend_guard_observes_without_selecting_a_setting():
    before=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        with pytest.raises(ValueError,match='no backend override'):F.native_backend()
        assert torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction is False
    finally:torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=before


def test_new_raw_modules_and_policy_review_are_in_both_source_closures():
    from part_ev_particle_field import submission as S
    from part_ev_particle_field_sporc import submission as SS
    for protocol,submission in ((P,S),(SP,SS)):
        for name in ('forward_policy','forward_verification'):
            path='part_ev_particle_field/'+name+'.py'
            assert protocol.source_allowed(path) and path in submission.REQUIRED_FILES
        assert 'part_ev_particle_field/AMP_FORWARD_POLICY_REVIEW.md' in protocol.SOURCE_FILES
