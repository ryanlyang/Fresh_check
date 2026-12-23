"""The scoped coordinate correction must retain the stricter structural mass check."""
import copy
from importlib import import_module
import pytest
import torch
from part_ev_native_geometry.policy import VERSION
from part_ev_native_geometry.verifier import validate_arrays,tensor_hash


@pytest.mark.parametrize('method',('sparse_code','mixed_orthogonal','reciprocal_refinement_v2_source'))
def test_structural_direct_mass_check_is_not_replaced_by_looser_envelope(method,tmp_path,monkeypatch):
    torch.set_num_threads(2);V=import_module('part_ev_'+method+'.verification')
    E=import_module('part_ev_'+method+'.evidence');Q=import_module('part_ev_'+method+'.packets')
    binding={'software_fixture':'structural_mass_guard'}
    proof=V.failures(torch.device('cpu'),packet_root=tmp_path,geometry_policy=VERSION,identity=binding)
    raw=Q.load(tmp_path,proof['packet']);cases=V.fixtures.structural_cases();found=False
    for name,x in cases.items():
        v=x[2];g=raw[name]['geometry'];i,j=torch.tril_indices(v.shape[-1],v.shape[-1])
        total=v.double()[:,:,i]+v.double()[:,:,j]
        exact=total[:,3].square()-total[:,:3].square().sum(1)
        high=(exact+8*torch.finfo(torch.float32).eps*total.square().sum(1)).clamp_min(1e-8).log()
        limit=2e-6+2e-5*g[:,3].double().abs();candidate=g[:,3].double()+4*limit
        options=(candidate<high-2e-6).nonzero()
        if not len(options):continue
        b,k=options[0].tolist();changed=copy.deepcopy(raw)
        changed[name]['geometry'][b,3,k]=candidate[b,k].float()
        w=changed[name]['geometry_witness'];w['geometry_sha256']=tensor_hash(changed[name]['geometry'])
        # The general cancellation envelope genuinely permits this perturbation.
        validate_arrays(v,changed[name]['geometry'],w['coordinates_i'],w['coordinates_j'])
        bad_mass=changed[name]['geometry'][:,3].clone();found=True;break
    assert found,'A cancellation-sensitive structural fixture is required'
    ref=Q.save(tmp_path,'probes/structural_mass_resealed.pt',changed,limit=8*2**20)
    direct=Q.close;hit=[]
    def observe(a,b,**kw):
        if a.shape==bad_mass.shape and torch.equal(a,bad_mass):hit.append(kw)
        return direct(a,b,**kw)
    monkeypatch.setattr(Q,'close',observe)
    with pytest.raises(ValueError,match='Numerical bound exceeded'):
        E.validate_failures(dict(proof,packet=ref),tmp_path,geometry_policy=VERSION,
            geometry_binding=binding,geometry_execution='cpu')
    assert hit==[dict(rtol=2e-5,atol=2e-6)]
