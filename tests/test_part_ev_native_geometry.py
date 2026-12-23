"""Scoped numerical verifier: synthetic/CPU only; no data or scheduler access."""
import copy
from decimal import Decimal,localcontext
from fractions import Fraction as F
from importlib import import_module
import math
from pathlib import Path
import random
import subprocess
import sys
import os
import shutil
from types import SimpleNamespace
import pytest
import torch
from part_ev_native_geometry import scalar as S
from part_ev_native_geometry.capture import capture
from part_ev_native_geometry.policy import VERSION,POLICY_SHA256
from part_ev_native_geometry.verifier import validate,validate_arrays,replay,tensor_hash
from part_ev_geometry_diagnostic import compute as C

ROOT=Path(__file__).resolve().parents[1]
BINDING=dict(source_sha256='a'*64,science_sha256='b'*64,job_id='fixture',rank=0,world_size=2,
             gpu='CPU_TEST_NOT_A100',source_package='synthetic',purpose='gradient',n=7,seed=1770)


def sample(n=7,seed=1770):
    from part_ev_sparse_code import fixtures,verification
    v=fixtures.batch(2,n,seed=seed)[0]['pf_vectors'];g=verification.geometry(v)
    w=capture(v,g,version=VERSION,binding=BINDING)
    return v,g,w


def check(v,g,w):return validate(v,g,w,version=VERSION,binding=BINDING,execution='cpu')


def test_exact_binary32_rounding_ties_subnormals_and_overflow():
    for a in (0.,S.TINY,-S.TINY,1.,-1.,2.**-126,2.**100):
        b=S.next32(a,True);mid=(S.exact(a)+S.exact(b))/2
        assert S.rn(mid)==(a if S.bits(a)%2==0 else b)
        assert S.rn(mid+(S.exact(b)-S.exact(a))/16)==b
        assert S.rn(mid-(S.exact(b)-S.exact(a))/16)==a
    assert S.rn(F(1,2**150))==0
    assert S.bits(S.rn(-F(1,2**151)))==0x80000000
    with pytest.raises(ValueError,match='overflow'):S.rn(S.OVERFLOW)
    # Independent hardware conversion check on exactly representable float64
    # samples, without using that conversion to resolve rational midpoint ties.
    r=random.Random(101)
    for _ in range(2000):
        x=math.ldexp(r.uniform(-1,1),r.randint(-145,120))
        assert S.bits(S.rn(F(x)))==S.bits(float(torch.tensor(x,dtype=torch.float64).float()))


def test_independent_atan_pi_and_decimal_transcendental_enclosures():
    p,q=S.pi_interval()
    pi=F(Decimal('3.1415926535897932384626433832795028841971693993751058209749445923'))
    assert p<pi<pi+F(1,10**63)<q
    assert q-p<F(1,2**170)
    for x,y in ((1.,1.),(-1.,1.),(-1.,-1.),(1.,-1.),(3.,2.),(1e30,1e-30)):
        low,high=S.phi_bounds(x,y,3)
        assert low<=math.atan2(y,x)<=high
    for x in (S.TINY,2.**-126,.1,1.,3.,2.**100):
        for name in ('sqrt','ln'):
            low,high=S.transcend(S.exact(x),name,1)
            with localcontext() as c:
                c.prec=160;target=getattr(Decimal.from_float(x),name)()
                nearest=S.rn(F(target))
            assert low<=nearest<=high


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
def test_complete_original_fixtures_controls_and_rng_unchanged(method,monkeypatch):
    torch.set_num_threads(2)
    from weaver.nn.model import ParticleTransformer as N
    monkeypatch.setattr(N.ParticleTransformer,'__init__',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No model')))
    fixtures=import_module('part_ev_'+method+'.fixtures');V=import_module('part_ev_'+method+'.verification')
    before=torch.get_rng_state().clone();largest=0
    for name,row in C.cases(fixtures).items():
        v=row['vectors'];g=V.geometry(v);original=g.clone()
        w=capture(v,g,version=VERSION,binding=BINDING);r=check(v,g,w)
        assert r['passed'] and not r['authorizes_training'] and r['mass_envelope_passed']
        assert r['stage_a']['occurrences']==2*len(v)*v.shape[-1]*(v.shape[-1]+1)//2
        assert torch.equal(original,g);largest=max(largest,r['stage_b']['maximum_tolerance_ratio'])
    assert torch.equal(before,torch.get_rng_state()) and largest<=1


def test_signed_zero_cache_keys_axes_and_quadrants():
    rows=[]
    for x in (0.,-0.,-3.,3.):
        for y in (0.,-0.):rows.append([x,y,0.,5.])
    v=torch.tensor(rows,dtype=torch.float32).T[None]
    from part_ev_sparse_code.verification import geometry
    g=geometry(v);w=capture(v,g,version=VERSION,binding=BINDING);check(v,g,w)
    assert S.coordinate_bounds(-3.,0.,0.,5.)[2][0]>0
    assert S.coordinate_bounds(-3.,-0.,0.,5.)[2][1]<0
    bad=copy.deepcopy(w);bad['coordinates_i'][:,2]=bad['coordinates_i'][:,2].abs()
    with pytest.raises(ValueError,match='Coordinate qualification'):check(v,g,bad)


def test_reported_rounding_mechanism_simulated_not_new_cuda_evidence():
    v,g,w=sample(128,4291);ci,cj=w['coordinates_i'],w['coordinates_j']
    # Reproduce the supplied two azimuths everywhere their particles occur.
    # This is a local constructed control, not a substitute for saved A100 data.
    for particle,phi in ((87,-.07104033976793289),(49,-.10514812916517258)):
        ci[1,2,w['i']==particle]=phi;cj[1,2,w['j']==particle]=phi
    g[:,:3]=replay(v,ci,cj);w['geometry_sha256']=tensor_hash(g)
    pair=int(((w['i']==87)&(w['j']==49)).nonzero()[0])
    assert float(g[1,0,pair])==-.002665791427716613
    assert not C.original_gate(v,g)['passed']
    assert check(v,g,w)['passed']
    # The legacy native/Tigris default remains strict and keeps this failure.
    for method in ('sparse_code','mixed_orthogonal'):
        E=import_module('part_ev_'+method+'.evidence')
        with pytest.raises(ValueError):E.validate_geometry(v,g)
        assert E.validate_geometry(v,g,geometry_policy=VERSION,witness=w,binding=BINDING,execution='cpu')['passed']


@pytest.mark.parametrize('field',range(3))
def test_coordinated_coordinate_and_feature_corruption_rejects(field):
    v,g,w=sample();ci=w['coordinates_i'];cj=w['coordinates_j']
    ci[:,field]+=.05;cj[:,field]+=.05
    g[:,:3]=replay(v,ci,cj);w['geometry_sha256']=tensor_hash(g)
    assert torch.equal(g[:,:3],replay(v,ci,cj))
    with pytest.raises(ValueError,match='Coordinate qualification'):check(v,g,w)


@pytest.mark.parametrize('field',range(4))
def test_independent_feature_and_mass_corruption_rejects_after_rehash(field):
    v,g,w=sample();g[:,field]+=.1;w['geometry_sha256']=tensor_hash(g)
    with pytest.raises(ValueError,match='replay|mass arithmetic'):check(v,g,w)


@pytest.mark.parametrize('change',('missing','shape','dtype','nonfinite','input','pair','runtime','binding','source','policy','cpu_claim'))
def test_witness_identity_and_complete_inventory_rejections(change):
    v,g,w=sample()
    if change=='missing':w.pop('coordinates_j')
    elif change=='shape':w['coordinates_i']=w['coordinates_i'][:,:,:-1]
    elif change=='dtype':w['coordinates_i']=w['coordinates_i'].double()
    elif change=='nonfinite':w['coordinates_j'][0,0,0]=float('nan')
    elif change=='input':v=v.clone();v[0,0,0]+=.1;w['vectors_sha256']=tensor_hash(v)
    elif change=='pair':w['i']=w['i'].flip(0)
    elif change=='runtime':w['runtime']['torch']='forged'
    elif change=='binding':w['binding']['rank']=1
    elif change=='source':w['native_sources']=dict(w['native_sources'],to_pt2='0'*64)
    elif change=='policy':w['policy_sha256']='0'*64
    elif change=='cpu_claim':
        with pytest.raises(ValueError,match='runtime/execution'):
            validate(v,g,w,version=VERSION,binding=BINDING,execution='cuda')
        return
    with pytest.raises(ValueError):check(v,g,w)


def test_padding_swaps_permutation_soft_values_and_extreme_domains():
    v,g,w=sample()
    # Reorder different-input occurrences while retaining valid shapes/hashes.
    w['coordinates_j']=w['coordinates_j'].flip(-1)
    with pytest.raises(ValueError,match='Coordinate qualification'):check(v,g,w)
    for z in (-1e-20,0.,1e-20):
        bounds=S.coordinate_bounds(1e-6,1e-10,z,1.)
        assert all(math.isfinite(a) and math.isfinite(b) and a<=b for a,b in bounds)
    # Exact gradual rounding is specified; underflow is not a blanket exception.
    assert S.coordinate_bounds(S.TINY,0.,0.,1.)[0]==(0.,0.)
    assert all(math.isfinite(a) and math.isfinite(b) for a,b in S.coordinate_bounds(1.,1.,1.,1.))
    for values in ((1e30,1e30,0.,1e31),(1.,1.,-1.,-1.),(1.,1.,-2.,1.)):
        with pytest.raises(ValueError,match='Unqualified'):S.coordinate_bounds(*values)


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
def test_full_cpu_active_gradients_and_structural_proof_consumers(method,tmp_path):
    torch.set_num_threads(2);V=import_module('part_ev_'+method+'.verification');E=import_module('part_ev_'+method+'.evidence')
    model=V.build_model(trim=False);spec={'model_inventories':{'candidate':[{'name':n} for n,_ in model.named_parameters()]}}
    r=V.active(torch.device('cpu'),packet_root=tmp_path,identity=BINDING,geometry_policy=VERSION)
    E.validate_active(r,spec,tmp_path,actual=False,geometry_policy=VERSION,geometry_binding=BINDING,geometry_execution='cpu')
    assert len(r['cases'])==3 and len(r['active'])==293
    structural=V.failures(torch.device('cpu'),packet_root=tmp_path,identity=BINDING,geometry_policy=VERSION)
    E.validate_failures(structural,tmp_path,geometry_policy=VERSION,geometry_binding=BINDING,geometry_execution='cpu')
    # Re-seal a packet with a mathematically corrupted coordinate; the raw CPU
    # reconstruction must reject it independently of its valid checksum.
    Q=import_module('part_ev_'+method+'.packets');raw=Q.load(tmp_path,r['cases'][0])
    raw['geometry_witness']['coordinates_i'][:,0]+=1
    new=Q.save(tmp_path,'probes/resealed_geometry_bad.pt',raw,limit=48*2**20)
    bad=copy.deepcopy(r);bad['cases'][0]=new
    with pytest.raises(ValueError,match='Coordinate qualification'):
        E.validate_active(bad,spec,tmp_path,actual=False,geometry_policy=VERSION,geometry_binding=BINDING,geometry_execution='cpu')


def test_port_policy_is_scoped_and_models_recipe_resources_unchanged():
    for method in ('sparse_code','mixed_orthogonal','measurement_axial','reciprocal_refinement'):
        c=import_module('part_ev_'+method+'_sporc.context').context()
        if method in ('sparse_code','mixed_orthogonal'):
            assert c.C.GEOMETRY_POLICY==VERSION
            assert c.C.POLICY['geometry_qualification']['policy_sha256']==POLICY_SHA256
            assert 'part_ev_native_geometry' in c.protocol.SOURCE_PACKAGES
        else:assert c.C.GEOMETRY_POLICY is None and 'geometry_qualification' not in c.C.POLICY
    for method,minutes in (('sparse_code',180),('mixed_orthogonal',240)):
        c=import_module('part_ev_'+method+'_sporc.context').context()
        assert c.C.MINUTES['benchmark']==minutes and c.C.POLICY['single_training_allocation']
        assert c.C.recipe()['total_steps']==1000000 and c.C.recipe()['global_batch_size']==512
        a=c.model.build_model(trim=False);b=c.source('model').build_model(trim=False)
        c.restart.compare(a.state_dict(),b.state_dict(),exact=True)


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
def test_all_sixteen_forward_witnesses_and_independent_classification_replay(method,tmp_path):
    from part_ev_native_geometry.verifier import validate_pool
    torch.set_num_threads(2);V=import_module('part_ev_'+method+'.verification');E=import_module('part_ev_'+method+'.evidence')
    Q=import_module('part_ev_'+method+'.packets');O=import_module('part_ev_'+method+'.oracle')
    rows,ref=V.forward_bank(torch.device('cpu'),packet_root=tmp_path,geometry_policy=VERSION,identity=BINDING)
    shared=Q.load(tmp_path,ref);keys={f'n{n}_s{s}' for s in (2409,4291) for n in (1,2,3,7,17,65,97,128)}
    validate_pool(shared,keys);assert len(rows)==16 and ref['bytes']<128*2**20
    model=V.build_model(trim=False).double().eval();model.load_state_dict(shared['state'])
    with torch.no_grad():
        for ref in rows:
            r=Q.load(tmp_path,ref);key=r['geometry_key'];g=shared['geometries'][key]
            E.validate_geometry(r['inputs'][2],g,geometry_policy=VERSION,witness=shared['geometry_witnesses'][key],
                binding=dict(BINDING,purpose='forward',n=r['n'],seed=r['seed']),execution='cpu')
            expected,*_=O.full(r['inputs'][1].double(),r['inputs'][3][:,0],dict(model.state_dict()),g.double())
            Q.close(r['outputs']['fp64'],expected,rtol=1e-8,atol=1e-10)
            Q.close(r['outputs']['fp32'].double(),expected,rtol=2e-5,atol=2e-6)
    for missing in ('geometry_witnesses','geometries'):
        bad=copy.deepcopy(shared);bad[missing].pop(next(iter(keys)))
        with pytest.raises(ValueError,match='inventory'):validate_pool(bad,keys)


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal','reciprocal_refinement_v2'))
def test_summary_consumers_require_source_job_rank_and_numerical_gate(method,tmp_path,monkeypatch):
    from part_ev_native_geometry.policy import proof_binding
    from part_ev_native_geometry import bank
    c=import_module('part_ev_'+method+'_sporc.context').context();E=c.port('evidence');seen=[]
    spec=dict(source_sha256='a'*64,science_sha256='b'*64)
    def active(row,spec,local,**kw):
        seen.append(kw)
        assert kw['geometry_policy']==VERSION and kw['geometry_execution']=='cuda'
        assert kw['geometry_binding']==proof_binding(spec,'777',row['binding']['rank'],'A100',c.C.SOURCE_PACKAGE)
        if row.get('corrupt'):raise ValueError('Coordinate qualification failed independently')
    source=SimpleNamespace(validate_active=active,validate_math=lambda *a,**k:None,
        validate_execution=lambda *a,**k:None,validate_failures=lambda *a,**k:None)
    fake=SimpleNamespace(C=c.C,source=lambda n:source,protocol=c.protocol)
    monkeypatch.setattr(E,'context',lambda:fake);monkeypatch.setattr(E,'M',source)
    bank_seen=[]
    monkeypatch.setattr(bank,'validate',lambda proof,fixtures,**kw:bank_seen.append(kw))
    rows=[]
    for rank in (0,1):
        amp=dict(amp=True,execution='actual_A100_rank_local',binding=proof_binding(spec,'777',rank,'A100',c.C.SOURCE_PACKAGE))
        rows.append(dict(rank=rank,world_size=2,job_id='777',gpu='A100',source_package=c.C.SOURCE_PACKAGE,
            root=f'probes/local_rank{rank}',hardware='actual_two_A100_rank_local_source_proofs',
            checks=dict(math={},active_amp=amp,active_fp32=dict(amp,amp=False),execution={},failures={},geometry_bank={})))
    E.validate_independent(rows,spec,packet_root=tmp_path,job_id='777',gpu='A100');assert len(seen)==len(bank_seen)==2
    assert all(r['version']==VERSION and r['execution']=='cuda' for r in bank_seen)
    missing=copy.deepcopy(rows);missing[1]['checks'].pop('geometry_bank')
    with pytest.raises(ValueError,match='source proof inventory'):
        E.validate_independent(missing,spec,packet_root=tmp_path,job_id='777',gpu='A100')
    bad=copy.deepcopy(rows);bad[1]['checks']['active_amp']['corrupt']=True
    bad[1]['checks']['active_fp32']=dict(bad[1]['checks']['active_amp'],amp=False)
    with pytest.raises(ValueError,match='rank1/precision_pool.*Coordinate qualification'):
        E.validate_independent(bad,spec,packet_root=tmp_path,job_id='777',gpu='A100')
    with pytest.raises(ValueError,match='source binding'):
        E.validate_independent(rows,spec,packet_root=tmp_path,job_id='OTHER',gpu='A100')


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal','reciprocal_refinement_v2'))
def test_frozen_verifier_is_complete_isolated_and_missing_dependency_rejects(method,tmp_path):
    c=import_module('part_ev_'+method+'_sporc.context').context();P=c.protocol
    source=tmp_path/'source';names=set(P.SOURCE_FILES)
    names|={p.relative_to(ROOT).as_posix() for package in P.SOURCE_PACKAGES for p in (ROOT/package).rglob('*.py')}
    for name in names:
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    manifest=P.inventory(source);P.write(tmp_path/'source_manifest.json',manifest)
    assert P.verify_snapshot(tmp_path)==P.digest(manifest)
    code="""
import sys,torch
from pathlib import Path
root=Path(sys.argv[1]);sys.path.insert(0,str(root))
from part_ev_native_geometry.capture import capture
from part_ev_native_geometry.verifier import validate
from part_ev_native_geometry.policy import VERSION
from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
v=torch.tensor([[[3.,0.],[0.,4.],[0.,0.],[5.,5.]]]);i,j=torch.tril_indices(2,2)
g=pairwise_lv_fts(v[:,:,i],v[:,:,j],num_outputs=4);w=capture(v,g,version=VERSION,binding={'frozen':'cpu'})
assert validate(v,g,w,version=VERSION,binding={'frozen':'cpu'},execution='cpu')['passed']
for n,m in tuple(sys.modules.items()):
 if n.startswith('part_ev_') and getattr(m,'__file__',None):assert Path(m.__file__).resolve().is_relative_to(root)
print('Frozen CPU coordinate reconstruction passed without checkout imports')
"""
    env=dict(os.environ,PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES='')
    proc=subprocess.run([sys.executable,'-B','-c',code,str(source)],cwd=tmp_path,env=env,text=True,capture_output=True)
    assert proc.returncode==0,proc.stdout+proc.stderr
    for name in ('scalar.py','capture.py','policy.py','verifier.py','bank.py','README.md'):
        old=source/'part_ev_native_geometry'/name;content=old.read_bytes();old.unlink()
        changed=P.inventory(source);P.write(tmp_path/'source_manifest.json',changed)
        with pytest.raises(ValueError,match='Complete scoped geometry'):P.verify_snapshot(tmp_path)
        old.write_bytes(content)
    P.write(tmp_path/'source_manifest.json',manifest)


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal','reciprocal_refinement_v2'))
def test_freezer_requires_new_files_before_creating_output(method,tmp_path,monkeypatch):
    c=import_module('part_ev_'+method+'_sporc.context').context();P=c.protocol;Smod=c.port('submission')
    names=set(P.SOURCE_FILES)|Smod.REQUIRED_FILES
    monkeypatch.setattr(Smod,'dirty_relevant',lambda _:[])
    monkeypatch.setattr(Smod,'command',lambda *a,**k:'a'*40)
    output=tmp_path/'checkpoints'/c.C.PACKAGE/'never_created'
    for file in ('scalar.py','capture.py','policy.py','verifier.py','bank.py','README.md'):
        omitted='part_ev_native_geometry/'+file
        tree='\0'.join(sorted(names-{omitted})).encode()+b'\0'
        monkeypatch.setattr(Smod.subprocess,'check_output',lambda *a,**k:tree)
        with pytest.raises(ValueError,match='source is not committed'):Smod.freeze(tmp_path,output,{})
        assert not output.exists()


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal','reciprocal_refinement_v2'))
def test_port_collector_passes_policy_and_job_identity_to_both_proof_families(method,tmp_path,monkeypatch):
    from part_ev_native_geometry.policy import proof_binding
    from part_ev_native_geometry import bank
    c=import_module('part_ev_'+method+'_sporc.context').context();V=c.port('verification');calls=[]
    spec=dict(source_sha256='a'*64,science_sha256='b'*64)
    def active(device,**kw):
        calls.append(('active',kw));return dict(amp=True,execution='gh200',binding=kw['identity'],shared_state='provisional')
    def failures(device,**kw):calls.append(('structural',kw));return dict(execution='gh200',binding=kw['identity'])
    verification=SimpleNamespace(math_checks=lambda **kw:{},active=active,failures=failures,
        geometry=lambda v:v,execution=lambda *a,**kw:{'packet':'completed'})
    def geometry_bank(*args,**kw):
        calls.append(('geometry_bank',dict(geometry_policy=kw['version'],identity=kw['binding'])));return {}
    monkeypatch.setattr(bank,'collect',geometry_bank)
    evidence=SimpleNamespace(validate_math=lambda *a,**k:None)
    fake=SimpleNamespace(C=c.C,source=lambda n:verification if n=='verification' else evidence)
    monkeypatch.setattr(V,'context',lambda:fake)
    runtime=SimpleNamespace(all_call=lambda action,world:action())
    r=V.independent(torch.device('cpu'),0,2,runtime,output=tmp_path,spec=spec,gpu='A100',job_id='777')
    assert [x[0] for x in calls]==['geometry_bank','active','structural']
    for _,kw in calls:
        assert kw['geometry_policy']==VERSION
        assert kw['identity']==proof_binding(spec,'777',0,'A100',c.C.SOURCE_PACKAGE)
    assert r['checks']['active_amp']['execution']=='actual_A100_rank_local'
    assert r['checks']['active_amp']['shared_state']=='completed'


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
def test_required_fresh_geometry_bank_all_cases_and_resealed_corruptions(method,tmp_path):
    from part_ev_native_geometry import bank
    torch.set_num_threads(2);V=import_module('part_ev_'+method+'.verification');Q=import_module('part_ev_'+method+'.packets')
    expected=C.cases(V.fixtures);actual=bank.cases(V.fixtures)
    assert list(actual)==list(expected) and len(actual)==27
    for name,(v,m) in actual.items():assert C.bit_equal(v,expected[name]['vectors']) and C.bit_equal(m,expected[name]['mask'])
    rng=torch.get_rng_state().clone()
    proof=bank.collect(V.fixtures,V.geometry,torch.device('cpu'),root=tmp_path,packets=Q,version=VERSION,binding=BINDING)
    assert torch.equal(rng,torch.get_rng_state())
    result=bank.validate(proof,V.fixtures,root=tmp_path,packets=Q,version=VERSION,binding=BINDING,execution='cpu')
    assert len(result)==27 and all(r['passed'] and not r['authorizes_training'] for r in result.values())
    assert proof['packet']['bytes']<8*2**20
    with pytest.raises(ValueError,match='bound geometry bank'):
        bank.validate(dict(proof,cases=list(reversed(proof['cases']))),V.fixtures,
            root=tmp_path,packets=Q,version=VERSION,binding=BINDING,execution='cpu')
    raw=Q.load(tmp_path,proof['packet'])
    for damage in ('missing_control','changed_input','coordinated_corruption'):
        bad=copy.deepcopy(raw)
        if damage=='missing_control':bad.pop('floor_neighborhood')
        elif damage=='changed_input':bad['hand_values']['vectors'][0,0,0]+=.1
        else:
            r=bad['hand_values'];w=r['witness'];w['coordinates_i'][:,0]+=1
            r['geometry'][:,:3]=replay(r['vectors'],w['coordinates_i'],w['coordinates_j'])
            w['geometry_sha256']=tensor_hash(r['geometry'])
        ref=Q.save(tmp_path,'probes/bank_'+damage+'.pt',bad,limit=8*2**20)
        with pytest.raises(ValueError):bank.validate(dict(proof,packet=ref),V.fixtures,
            root=tmp_path,packets=Q,version=VERSION,binding=BINDING,execution='cpu')
    with pytest.raises(ValueError,match='bound geometry bank'):
        bank.validate(proof,V.fixtures,root=tmp_path,packets=Q,version=VERSION,binding=BINDING,execution='cuda')


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal'))
def test_summary_and_dispatch_reconstruct_and_block_on_coordinate_failure(method,tmp_path,monkeypatch):
    c=import_module('part_ev_'+method+'_sporc.context').context();P=c.protocol;E=c.port('evidence');Smod=c.port('submission')
    for name in ('campaign.json','benchmark.json','summary.json'):(tmp_path/name).write_text('{"passed":true}')
    calls=[]
    def reconstruct(*args,**kw):
        calls.append(kw['packet_root']);raise ValueError('Coordinate qualification failed in raw evidence')
    monkeypatch.setattr(E,'summarize',reconstruct)
    monkeypatch.setattr(P,'load_launch',lambda *a,**k:{'auto_production':True})
    monkeypatch.setattr(P,'load',lambda *a,**k:{})
    def checked(path):
        assert Path(path).name!='summary.json','Saved green summary must not authorize production'
        return {}
    monkeypatch.setattr(P,'checked',checked)
    monkeypatch.setattr(Smod,'authenticate_dispatch',lambda *a:None)
    monkeypatch.setattr(Smod,'submit_one',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No submission')))
    result=P.review(tmp_path)
    assert not result['passed'] and not result['authorizes_training'] and 'Coordinate qualification' in result['failures'][0]
    with pytest.raises(ValueError,match='Coordinate qualification'):Smod.dispatch(tmp_path)
    assert len(calls)==2 and not (tmp_path/'production.json').exists()
