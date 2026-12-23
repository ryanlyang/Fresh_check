"""Approved exact arithmetic set, mandatory source proofs and unchanged classifiers."""
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import os
import shutil
import subprocess
import sys
import pytest
import torch
from part_ev_native_mass import policy as P
from part_ev_native_mass.capture import capture
from part_ev_native_mass.verifier import validate,validate_numeric,mass_options,tensor_hash
from part_ev_native_geometry.policy import proof_binding

METHODS=('measurement_axial','sparse_code','mixed_orthogonal','reciprocal_refinement_v2')
ROOT=Path(__file__).resolve().parents[1]
BINDING=proof_binding(dict(source_sha256='a'*64,science_sha256='b'*64),'CPU_fixture',0,'CPU_TEST_NOT_A100','synthetic')


def sample(packed=False):
    from part_ev_sparse_code import verification as V
    raw=V.fixtures.structural_cases()['singleton'];v,mask=raw[2],raw[3]
    if packed:
        from part_ev_measurement_axial.pairs import PairEncoder
        g=PairEncoder.geometry(v,mask[:,0])
    else:g=V.geometry(v)
    w=capture(v,mask,g,version=P.VERSION,binding=BINDING,packed=packed)
    return v,mask,g,w


@pytest.mark.parametrize('packed',(False,True))
def test_reported_cuda_mode_passes_but_interpolated_and_outside_values_fail(packed):
    from scripts.review_part_ev_structural_mass import mass_options as independent_review
    v,m,g,w=sample(packed);raw=g[0] if packed else g
    assert mass_options(tuple(v[1,:,0].tolist()),tuple(v[1,:,0].tolist()))==independent_review(tuple(v[1,:,0].tolist()),tuple(v[1,:,0].tolist()))
    for value,passed in ((1.3863554000854492,True),(1.3863248825073242,False),(1.5,False)):
        if packed:raw[1,3]=value
        else:raw[1,3,0]=value
        w['geometry_sha256']=tensor_hash(raw)
        if passed:
            r=validate(v,m,g,w,version=P.VERSION,binding=BINDING,execution='cpu',packed=packed)
            assert r['passed'] and r['mass_envelope_passed'] and r['authorizes_training'] is False
        else:
            with pytest.raises(ValueError,match='finite-program mismatch'):
                validate(v,m,g,w,version=P.VERSION,binding=BINDING,execution='cpu',packed=packed)


@pytest.mark.parametrize('field',('missing','format','policy_sha256','native_sources','runtime','execution',
    'binding','packed','vectors_sha256','mask_sha256','geometry_sha256','pairs_sha256'))
def test_every_witness_identity_is_required_even_after_packet_resealing(field):
    v,m,g,w=sample();bad=deepcopy(w)
    if field=='missing':bad.pop('pairs_sha256')
    elif field in ('runtime','native_sources','binding'):bad[field]={}
    elif field=='packed':bad[field]=True
    else:bad[field]='forged'
    with pytest.raises(ValueError):validate(v,m,g,bad,version=P.VERSION,binding=BINDING,execution='cpu')


def test_policy_cannot_be_widened_at_runtime_or_reuse_an_old_identity(monkeypatch):
    v,m,g,w=sample();monkeypatch.setitem(P.POLICY,'log_representable_steps',20)
    with pytest.raises(ValueError,match='Exact approved structural mass policy'):
        validate(v,m,g,w,version=P.VERSION,binding=BINDING,execution='cpu')


def test_wrong_packed_order_count_mask_and_poisoned_padding():
    from part_ev_measurement_axial import fixtures
    from part_ev_measurement_axial.pairs import PairEncoder
    x=fixtures.structural_cases()['poisoned'];v,m=x[2],x[3];g=PairEncoder.geometry(v,m[:,0])
    assert bool(v.isnan().any())
    assert validate_numeric(v,m,g,packed=True)['passed']
    changed=(g[0],tuple(t.flip(0) for t in g[1]),g[2])
    with pytest.raises(ValueError,match='pair order'):validate_numeric(v,m,changed,packed=True)
    with pytest.raises(ValueError,match='layout'):validate_numeric(v,m,(g[0],g[1],g[2]-1),packed=True)
    badmask=m.clone();badmask[0,0,-1]=False
    with pytest.raises(ValueError,match='pair order'):validate_numeric(v,badmask,g,packed=True)


@pytest.mark.parametrize('method',METHODS)
def test_complete_native_structural_source_proofs_and_resealed_bad_mass(method,tmp_path):
    torch.set_num_threads(2);c=import_module('part_ev_'+method+'_sporc.context').context()
    V=c.source('verification');E=c.source('evidence');Q=c.source('packets');packed=method=='measurement_axial'
    collector=dict(mass_policy=P.VERSION,identity=BINDING)
    consumer=dict(mass_policy=P.VERSION,mass_binding=BINDING,mass_execution='cpu')
    if c.C.GEOMETRY_POLICY is not None:
        collector['geometry_policy']=c.C.GEOMETRY_POLICY
        consumer.update(geometry_policy=c.C.GEOMETRY_POLICY,geometry_binding=BINDING,geometry_execution='cpu')
    # The new collection is observational: exactly the same native values and
    # caller RNG as the original proof programme, before any policy is applied.
    initial_rng=torch.get_rng_state().clone()
    legacy=V.failures(torch.device('cpu'),packet_root=tmp_path/'legacy')
    legacy_rng=torch.get_rng_state().clone();torch.set_rng_state(initial_rng)
    proof=V.failures(torch.device('cpu'),packet_root=tmp_path,**collector)
    assert torch.equal(legacy_rng,torch.get_rng_state())
    legacy_raw=Q.load(tmp_path/'legacy',legacy['packet']);fresh_raw=Q.load(tmp_path,proof['packet'])
    c.restart.compare(legacy_raw,{name:{k:v for k,v in case.items() if k in ('geometry','logits')}
        for name,case in fresh_raw.items()},exact=True)
    E.validate_failures(proof,tmp_path,**consumer)
    # Standalone capture/reference qualification itself has no random draws.
    inputs=V.fixtures.structural_cases();raw=Q.load(tmp_path,proof['packet'])
    rng=torch.get_rng_state().clone()
    for name,x in inputs.items():
        assert validate_numeric(x[2],x[3],raw[name]['geometry'],packed=packed)['passed']
    assert torch.equal(rng,torch.get_rng_state())
    for missing in ('mass_policy','binding'):
        bad=deepcopy(proof);bad.pop(missing)
        with pytest.raises(ValueError,match='Bound (approved structural mass|structural geometry)'):
            E.validate_failures(bad,tmp_path,**consumer)
    bad=deepcopy(raw);g=bad['singleton']['geometry'];values=g[0] if packed else g
    if packed:values[1,3]=1.3863248825073242
    else:values[1,3,0]=1.3863248825073242
    bad['singleton']['mass_witness']['geometry_sha256']=tensor_hash(values)
    if 'geometry_witness' in bad['singleton']:bad['singleton']['geometry_witness']['geometry_sha256']=tensor_hash(values)
    ref=Q.save(tmp_path,'probes/resealed_mass_between_modes.pt',bad,limit=8*2**20)
    with pytest.raises(ValueError,match='finite-program mismatch'):
        E.validate_failures(dict(proof,packet=ref),tmp_path,**consumer)


@pytest.mark.parametrize('method',METHODS)
def test_fresh_policy_unchanged_recipe_walltime_and_complete_isolated_closure(method,tmp_path):
    c=import_module('part_ev_'+method+'_sporc.context').context();p=c.protocol
    assert c.C.MASS_POLICY==P.VERSION and c.C.POLICY['mass_qualification']==dict(version=P.VERSION,policy_sha256=P.POLICY_SHA256)
    assert c.C.MINUTES['benchmark']==dict(measurement_axial=360,sparse_code=180,mixed_orthogonal=240,reciprocal_refinement_v2=135)[method]
    assert c.C.recipe()['total_steps']==1000000 and c.C.recipe()['global_batch_size']==512 and c.C.recipe()['epochs']==50
    source=tmp_path/'source';names=set(p.SOURCE_FILES)
    names|={f.relative_to(ROOT).as_posix() for package in p.SOURCE_PACKAGES for f in (ROOT/package).rglob('*.py')}
    for name in names:
        out=source/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,out)
    p.write(tmp_path/'source_manifest.json',p.inventory(source));p.verify_snapshot(tmp_path,mass_required=True)
    code="""
import sys,torch
from pathlib import Path
from importlib import import_module
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
c=import_module(sys.argv[2]+'.context').context()
from part_ev_native_mass.capture import capture
from part_ev_native_mass.verifier import validate
from part_ev_native_mass.policy import VERSION
from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
v=torch.tensor([[[3.,0.],[0.,4.],[0.,0.],[5.,5.]]]);m=torch.ones(1,1,2,dtype=torch.bool);i,j=torch.tril_indices(2,2)
g=pairwise_lv_fts(v[:,:,i],v[:,:,j],num_outputs=4);w=capture(v,m,g,version=VERSION,binding={'frozen':'cpu'})
assert c.C.MASS_POLICY==VERSION and validate(v,m,g,w,version=VERSION,binding={'frozen':'cpu'},execution='cpu')['passed']
for n,mod in tuple(sys.modules.items()):
 if n.startswith('part_ev_') and getattr(mod,'__file__',None):assert Path(mod.__file__).resolve().is_relative_to(root)
"""
    proc=subprocess.run([sys.executable,'-B','-c',code,str(source),c.C.PACKAGE],cwd=tmp_path,
        env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=''),text=True,capture_output=True)
    assert proc.returncode==0,proc.stdout+proc.stderr
    for file in ('policy.py','verifier.py','capture.py','README.md'):
        f=source/'part_ev_native_mass'/file;content=f.read_bytes();f.unlink();p.write(tmp_path/'source_manifest.json',p.inventory(source))
        with pytest.raises(ValueError,match='Complete approved structural mass'):p.verify_snapshot(tmp_path)
        f.write_bytes(content)


def test_original_reciprocal_v1_stays_legacy():
    c=import_module('part_ev_reciprocal_refinement_sporc.context').context()
    assert c.C.MASS_POLICY is None and 'mass_qualification' not in c.C.POLICY
    assert 'part_ev_native_mass' not in c.protocol.SOURCE_PACKAGES


def test_mass_envelope_remains_additional_even_if_finite_program_reference_is_wrong(monkeypatch):
    from part_ev_native_mass import verifier as V
    v,m,g,w=sample();g[:,3]+=.5
    monkeypatch.setattr(V,'mass_options',lambda *a:((0.,-100.,100.),))
    with pytest.raises(ValueError,match='mass arithmetic roundoff envelope'):V.validate_numeric(v,m,g)


def test_overflow_nonfinite_and_unknown_layout_cannot_expand_admitted_arithmetic():
    v,m,g,w=sample();bad=v.clone();bad[1,:,0]=torch.finfo(torch.float32).max
    with pytest.raises(ValueError,match='Unsupported mass arithmetic'):validate_numeric(bad,m,g)
    bad=v.clone();bad[1,0,0]=float('nan')
    with pytest.raises(ValueError,match='Finite mass operands'):validate_numeric(bad,m,g)
    with pytest.raises(ValueError,match='feature shape'):validate_numeric(v,m,g[:,:,:0])


@pytest.mark.parametrize('method',METHODS)
def test_both_rank_consumers_and_collector_require_mass_policy_identity(method,tmp_path,monkeypatch):
    c=import_module('part_ev_'+method+'_sporc.context').context();E=c.port('evidence');V=c.port('verification')
    spec=dict(source_sha256='a'*64,science_sha256='b'*64);seen=[]
    def structural(row,local,**kw):
        assert kw['mass_policy']==P.VERSION and kw['mass_execution']=='cuda'
        assert kw['mass_binding']==proof_binding(spec,'777',row['rank'],'A100',c.C.SOURCE_PACKAGE)
        seen.append(row['rank'])
        if row.get('corrupt'):raise ValueError('Structural mass finite-program mismatch in independently read raw packet')
    source=SimpleNamespace(validate_active=lambda *a,**k:None,validate_math=lambda *a,**k:None,
        validate_execution=lambda *a,**k:None,validate_failures=structural)
    fake=SimpleNamespace(C=c.C,source=lambda n:source,protocol=c.protocol)
    monkeypatch.setattr(E,'context',lambda:fake);monkeypatch.setattr(E,'M',source)
    from part_ev_native_geometry import bank
    monkeypatch.setattr(bank,'validate',lambda *a,**k:None)
    rows=[]
    for rank in (0,1):
        amp=dict(amp=True,execution='actual_A100_rank_local',binding=proof_binding(spec,'777',rank,'A100',c.C.SOURCE_PACKAGE))
        checks=dict(math={},active_amp=amp,active_fp32=dict(amp,amp=False),execution={},failures={'rank':rank})
        if c.C.GEOMETRY_POLICY is not None:checks['geometry_bank']={}
        rows.append(dict(rank=rank,world_size=2,job_id='777',gpu='A100',source_package=c.C.SOURCE_PACKAGE,
            root=f'probes/local_rank{rank}',checks=checks,hardware='actual_two_A100_rank_local_source_proofs'))
    E.validate_independent(rows,spec,packet_root=tmp_path,job_id='777',gpu='A100');assert seen==[0,1]
    rows[1]['checks']['failures']['corrupt']=True
    with pytest.raises(ValueError,match='rank1/failures.*finite-program mismatch'):
        E.validate_independent(rows,spec,packet_root=tmp_path,job_id='777',gpu='A100')
    calls=[]
    def failures(device,**kw):calls.append(kw);return {}
    verification=SimpleNamespace(math_checks=lambda **k:{},active=lambda *a,**k:dict(amp=True,shared_state='raw'),
        execution=lambda *a,**k:dict(packet='completed'),failures=failures,geometry=lambda v:v)
    monkeypatch.setattr(bank,'collect',lambda *a,**k:{})
    fake=SimpleNamespace(C=c.C,source=lambda n:verification if n=='verification' else source)
    monkeypatch.setattr(V,'context',lambda:fake)
    R=SimpleNamespace(all_call=lambda action,world:action())
    V.independent(torch.device('cpu'),1,2,R,output=tmp_path,spec=spec,gpu='A100',job_id='777')
    assert len(calls)==1 and calls[0]['mass_policy']==P.VERSION
    assert calls[0]['identity']==proof_binding(spec,'777',1,'A100',c.C.SOURCE_PACKAGE)


@pytest.mark.parametrize('method',METHODS)
def test_summary_dispatch_and_old_snapshot_routing_cannot_bypass_mass(method,tmp_path,monkeypatch):
    c=import_module('part_ev_'+method+'_sporc.context').context();p=c.protocol;E=c.port('evidence');S=c.port('submission')
    out=tmp_path/'legacy';source=out/'source';source.mkdir(parents=True)
    (source/'old.py').write_text('# synthetic old snapshot\n');p.write(out/'source_manifest.json',p.inventory(source))
    assert p.verify_snapshot(out)==p.digest(p.inventory(source))
    with pytest.raises(ValueError,match='Complete approved structural mass'):p.verify_snapshot(out,mass_required=True)
    partial=source/'part_ev_native_mass';partial.mkdir();(partial/'__init__.py').write_text('')
    p.write(out/'source_manifest.json',p.inventory(source))
    with pytest.raises(ValueError,match='Complete approved structural mass'):p.verify_snapshot(out)
    for name in ('campaign.json','benchmark.json','summary.json'):(tmp_path/name).write_text('{"passed":true}')
    calls=[]
    def reconstruct(*args,**kw):calls.append(kw['packet_root']);raise ValueError('Structural mass finite-program mismatch in raw evidence')
    monkeypatch.setattr(E,'summarize',reconstruct)
    monkeypatch.setattr(p,'load_launch',lambda *a,**k:{'auto_production':True})
    monkeypatch.setattr(p,'load',lambda *a,**k:{})
    def checked(path):
        assert Path(path).name!='summary.json','Saved green summary cannot authorize production'
        return {}
    monkeypatch.setattr(p,'checked',checked);monkeypatch.setattr(S,'authenticate_dispatch',lambda *a:None)
    monkeypatch.setattr(S,'submit_one',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No submission')))
    result=p.review(tmp_path)
    assert not result['passed'] and not result['authorizes_training'] and 'mass finite-program' in result['failures'][0]
    with pytest.raises(ValueError,match='mass finite-program'):S.dispatch(tmp_path)
    assert len(calls)==2 and not (tmp_path/'production.json').exists()
