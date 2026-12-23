"""Existing geometry rule in fresh v2 snapshots, without changing reciprocal dynamics."""
from copy import deepcopy
from importlib import import_module
import pytest
import torch
from part_ev_native_geometry import bank
from part_ev_native_geometry.capture import capture
from part_ev_native_geometry.policy import VERSION,POLICY_SHA256
from part_ev_native_geometry.verifier import replay,tensor_hash
from part_ev_reciprocal_refinement_v2_sporc.context import context

BINDING=dict(source_sha256='a'*64,science_sha256='b'*64,job_id='CPU_fixture',rank=0,world_size=2,
    gpu='CPU_TEST_NOT_A100',source_package='part_ev_reciprocal_refinement_v2_source')


def test_v2_only_opt_in_and_identical_geometry_fixture_bank(tmp_path):
    torch.set_num_threads(2);c=context();old=import_module('part_ev_reciprocal_refinement_sporc.context').context()
    assert c.C.GEOMETRY_POLICY==VERSION and old.C.GEOMETRY_POLICY is None
    assert c.C.POLICY['geometry_qualification']['policy_sha256']==POLICY_SHA256
    assert {k:v for k,v in c.C.POLICY.items() if k not in ('geometry_qualification','mass_qualification')}==old.C.POLICY
    assert c.C.recipe()==old.C.recipe() and c.C.MINUTES==old.C.MINUTES and c.C.MINUTES['benchmark']==135
    assert 'part_ev_native_geometry/bank.py' in c.protocol.SOURCE_FILES
    from part_ev_sparse_code import fixtures as reference
    actual=bank.cases(c.source('fixtures'));expected=bank.cases(reference)
    for name,(v,m) in actual.items():
        assert torch.equal(v,expected[name][0]) and torch.equal(m,expected[name][1])
    V=c.source('verification');Q=c.source('packets');rng=torch.get_rng_state().clone()
    proof=bank.collect(V.fixtures,V.geometry,torch.device('cpu'),root=tmp_path,packets=Q,version=VERSION,binding=BINDING)
    checks=bank.validate(proof,V.fixtures,root=tmp_path,packets=Q,version=VERSION,binding=BINDING,execution='cpu')
    assert len(checks)==27 and all(r['passed'] for r in checks.values()) and torch.equal(rng,torch.get_rng_state())
    for missing in ('policy.py','capture.py','verifier.py','scalar.py','bank.py'):
        assert 'part_ev_native_geometry/'+missing in c.protocol.SOURCE_FILES


def test_v2_full_active_gradients_and_structural_proofs_require_witnesses(tmp_path):
    torch.set_num_threads(2);c=context();V=c.source('verification');E=c.source('evidence');Q=c.source('packets')
    spec={'model_inventories':{'candidate':c.model.inventory(V.build_model(trim=False))}}
    row=V.active(torch.device('cpu'),packet_root=tmp_path,identity=BINDING,geometry_policy=VERSION)
    E.validate_active(row,spec,tmp_path,actual=False,geometry_policy=VERSION,geometry_binding=BINDING,geometry_execution='cpu')
    assert len(row['cases'])==3 and len(row['active'])==147
    structural=V.failures(torch.device('cpu'),packet_root=tmp_path,identity=BINDING,geometry_policy=VERSION)
    E.validate_failures(structural,tmp_path,geometry_policy=VERSION,geometry_binding=BINDING,geometry_execution='cpu')
    bad=deepcopy(row);bad.pop('geometry_policy')
    with pytest.raises(ValueError,match='Bound scoped native geometry'):
        E.validate_active(bad,spec,tmp_path,actual=False,geometry_policy=VERSION,geometry_binding=BINDING,geometry_execution='cpu')
    r=Q.load(tmp_path,row['cases'][0]);r['geometry_witness']['coordinates_i'][:,0]+=1
    ref=Q.save(tmp_path,'probes/v2_resealed_bad_geometry.pt',r,limit=48*2**20)
    bad=deepcopy(row);bad['cases'][0]=ref
    with pytest.raises(ValueError,match='Coordinate qualification'):
        E.validate_active(bad,spec,tmp_path,actual=False,geometry_policy=VERSION,geometry_binding=BINDING,geometry_execution='cpu')


def test_v2_all_sixteen_forward_witnesses_and_forces_unchanged(tmp_path):
    torch.set_num_threads(2);c=context();V=c.source('verification');E=c.source('evidence');Q=c.source('packets');O=c.source('oracle')
    rows,ref=V.forward_bank(torch.device('cpu'),packet_root=tmp_path,geometry_policy=VERSION,identity=BINDING)
    shared=Q.load(tmp_path,ref);assert len(rows)==len(shared['geometry_witnesses'])==16
    model=V.build_model(trim=False).double().eval();model.load_state_dict(shared['state'])
    with torch.no_grad():
        for ref in rows:
            r=Q.load(tmp_path,ref);key=r['geometry_key'];g=shared['geometries'][key]
            E.validate_geometry(r['inputs'][2],g,geometry_policy=VERSION,witness=shared['geometry_witnesses'][key],
                binding=dict(BINDING,purpose='forward',n=r['n'],seed=r['seed']),execution='cpu')
            expected,states=O.full(r['inputs'][1].double(),r['inputs'][3][:,0],dict(model.state_dict()),g.double(),return_codes=True)
            Q.close(r['outputs']['fp64'],expected,rtol=1e-8,atol=1e-10)
            Q.close(r['outputs']['fp32'].double(),expected,rtol=2e-5,atol=2e-6)
            for k in range(3):
                for j in range(2):Q.close(r['forces']['fp64'][k][j],states[k]['steps'][j]['force'],rtol=1e-7,atol=1e-9)


def test_known_geometry_counterexample_keeps_v1_failure_and_qualifies_v2_reference():
    c=context();V=c.source('verification');E=c.source('evidence')
    v=V.fixtures.batch(2,128,seed=4291)[0]['pf_vectors'];g=V.geometry(v)
    w=capture(v,g,version=VERSION,binding=BINDING)
    for particle,phi in ((87,-.07104033976793289),(49,-.10514812916517258)):
        w['coordinates_i'][1,2,w['i']==particle]=phi;w['coordinates_j'][1,2,w['j']==particle]=phi
    g[:,:3]=replay(v,w['coordinates_i'],w['coordinates_j']);w['geometry_sha256']=tensor_hash(g)
    legacy=import_module('part_ev_reciprocal_refinement.evidence')
    with pytest.raises(ValueError):legacy.validate_geometry(v,g)
    assert E.validate_geometry(v,g,geometry_policy=VERSION,witness=w,binding=BINDING,execution='cpu')['passed']
