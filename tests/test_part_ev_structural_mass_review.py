"""A numerical investigation must not silently replace any admission check."""
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from scripts import review_part_ev_structural_mass as R


def test_reported_singleton_values_follow_distinct_native_reduction_orders():
    from part_ev_measurement_axial import fixtures
    v=fixtures.structural_cases()['singleton'][2][1,:,0].tolist()
    options=R.mass_options(tuple(v),tuple(v))
    assert {m for m,_,_ in options}=={4.,4.000244140625}
    cpu=1.3862943649291992;cuda=1.3863554000854492
    assert all(any(lo<=a<=hi for _,lo,hi in options) for a in (cpu,cuda))
    pair=dict(left=v,right=v,index=[1,0,0],saved=cuda,cpu_fp32=cpu)
    row=R.review_case(dict(case='singleton',rank=0,pairs=[pair]))
    assert row['finite_program_matches'] and row['legacy_direct_failures']==1
    assert row['maximum_legacy_ratio']==pytest.approx(2.0532660854469245)
    # A value between the admissible modes is not excused by an enlarged interval.
    pair['saved']=(cpu+cuda)/2
    assert not R.review_case(dict(case='corrupt_between_modes',rank=0,pairs=[pair]))['finite_program_matches']


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal','reciprocal_refinement_v2_source','measurement_axial'))
def test_reported_mass_still_fails_original_structural_comparison(method):
    V=import_module('part_ev_'+method+'.verification');Q=import_module('part_ev_'+method+'.packets')
    x=V.fixtures.structural_cases()['singleton']
    geo=V.PairEncoder.geometry(x[2],x[3][:,0]) if method=='measurement_axial' else V.geometry(x[2])
    reference=geo[0] if isinstance(geo,tuple) else geo
    changed=reference.clone()
    if method=='measurement_axial':changed[1,3]=1.3863554000854492
    else:changed[1,3,0]=1.3863554000854492
    with pytest.raises(ValueError,match='Numerical bound exceeded'):
        Q.close(changed,reference,rtol=2e-5,atol=2e-6)


def test_every_cpu_structural_pair_matches_materialized_finite_program():
    from part_ev_sparse_code import verification as V
    torch.set_num_threads(2)
    for name,x in V.fixtures.structural_cases().items():
        v=x[2];g=V.geometry(v);i,j=torch.tril_indices(v.shape[-1],v.shape[-1]);pairs=[]
        for b in range(len(v)):
            for p,(a,z) in enumerate(zip(i.tolist(),j.tolist())):
                pairs.append(dict(left=v[b,:,a].tolist(),right=v[b,:,z].tolist(),index=[b,a,z],
                    saved=float(g[b,3,p]),cpu_fp32=float(g[b,3,p])))
        assert R.review_case(dict(case=name,rank=0,pairs=pairs))['finite_program_matches']


def test_read_only_frozen_extraction_isolated_and_never_authorizes_training(tmp_path):
    # Only the actual native expression, synthetic vectors and packet loading
    # execute; model constructors deliberately fail if accidentally reached.
    from part_ev_measurement_axial import fixtures
    from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
    v=fixtures.structural_cases()['singleton'][2]
    i,j=torch.tril_indices(1,1);g=pairwise_lv_fts(v[:,:,i],v[:,:,j],num_outputs=4)
    g[1,3,0]=1.3863554000854492
    source=tmp_path/'source'/'part_ev_sparse_code_sporc';source.mkdir(parents=True)
    (source/'__init__.py').write_text('')
    code="""
from types import SimpleNamespace
import torch
from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
def context():
    def forbidden(*a,**k):raise AssertionError('No model construction or training in review')
    def geometry(v):
        i,j=torch.tril_indices(v.shape[-1],v.shape[-1]);return pairwise_lv_fts(v[:,:,i],v[:,:,j],num_outputs=4)
    def checked(p):return dict(job_id='CPU_fixture',checks=dict(independent=[dict(rank=k,root='probes',checks=dict(failures=dict(packet={}))) for k in (0,1)]))
    vectors=torch.load(__file__.replace('context.py','vectors.pt'),weights_only=True)
    raw=torch.load(__file__.replace('context.py','packet.pt'),weights_only=True)
    V=SimpleNamespace(geometry=geometry,fixtures=SimpleNamespace(structural_cases=lambda:dict(singleton=[None,None,vectors,None])))
    return SimpleNamespace(protocol=SimpleNamespace(verify_snapshot=lambda p:'a'*64,checked=checked),
        source=lambda name:V if name=='verification' else SimpleNamespace(load=lambda *a:raw),build_model=forbidden)
"""
    (source/'context.py').write_text(code)
    torch.save(v,source/'vectors.pt');torch.save(dict(singleton=dict(geometry=g)),source/'packet.pt')
    before={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    proc=subprocess.run([sys.executable,'-B',str(Path(R.__file__)),
        '--run','part_ev_sparse_code_sporc='+str(tmp_path)],text=True,capture_output=True)
    assert proc.returncode==0,proc.stdout+proc.stderr
    report=json.loads(proc.stdout)
    assert report['complete'] and report['runs'][0]['finite_program_matches']
    assert report['authorizes_training'] is False and report['changes_existing_admission'] is False
    assert before=={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
