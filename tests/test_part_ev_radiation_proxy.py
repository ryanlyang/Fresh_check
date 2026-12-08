"""Proxy arithmetic regression; synthetic ULP injection is NOT a ROOT reproducer."""
from copy import deepcopy
from unittest.mock import patch
import pytest
import torch
from part_ev_radiation import geometry as G
from part_ev_radiation.config import SCIENCE
from part_ev_radiation.proxy_checks import check
from part_ev_radiation.proxy_evidence import validate

torch.set_num_threads(1)


@pytest.mark.parametrize('composite',(False,True))
def test_proxy_reuses_one_norm_under_injected_repacking_ulp(composite):
    p=torch.tensor([[[.7,.3,.2,0.]]],dtype=torch.float64)
    original=torch.linalg.vector_norm
    p[...,3]=original(p[...,:3],dim=-1)*(1-5e-13)
    calls=[]
    def reduction(x,*a,**kw):
        value=original(x,*a,**kw)
        if x.shape[-1]==3:
            calls.append(x.stride())
            if len(calls)>1:return torch.nextafter(value,torch.full_like(value,float('inf')))
        return value
    with patch('torch.linalg.vector_norm',side_effect=reduction):
        r=G.coordinates(p,torch.ones(1,1,dtype=torch.bool),composite=composite)
    assert len(calls)==1 and r['mass2'].item()==0 and r['lifted'].item()
    # This exactly demonstrates the hypothesized failure mode of the old
    # two-reduction expression, without claiming a captured CUDA failure.
    radius=original(p[...,:3],dim=-1)
    higher=torch.nextafter(radius,torch.full_like(radius,float('inf')))
    assert ((radius-higher)*(radius+higher)).item()<0


@pytest.mark.parametrize('composite',(False,True))
def test_causality_boundary_not_relaxed(composite):
    tol=SCIENCE['composite_causal_rtol' if composite else 'input_causal_rtol']
    threshold=torch.tensor(1.-tol,dtype=torch.float64)
    inside=torch.nextafter(threshold,torch.tensor(float('inf'),dtype=torch.float64))
    outside=torch.nextafter(threshold,torch.tensor(-float('inf'),dtype=torch.float64))
    p=torch.tensor([[[1.,0.,0.,1.]]],dtype=torch.float64);valid=torch.ones(1,1,dtype=torch.bool)
    p[...,3]=inside
    assert G.coordinates(p,valid,composite=composite)['lifted'].item()
    p[...,3]=outside
    with pytest.raises(FloatingPointError,match='Spacelike'):G.coordinates(p,valid,composite=composite)


def test_collected_cpu_proxy_evidence():
    result=check(torch.device('cpu'));validate(result)
    assert len(result['cases'])==96 and result['device']=='cpu'


@pytest.mark.parametrize('bad',('missing','negative','gradient','coverage','nonfinite','invalid'))
def test_proxy_evidence_cannot_be_approved_by_flag(bad):
    from tests._radiation_fixture import proxy_fixture
    r=deepcopy(proxy_fixture())
    if bad=='missing':r.pop('cases')
    elif bad=='negative':r['cases'][0]['nonnegative_mass']=False
    elif bad=='gradient':r['gradient_tolerance_ratio']=1.01
    elif bad=='coverage':r['cases'][-1]=r['cases'][0]
    elif bad=='nonfinite':r['mass_roundoff_units']=float('nan')
    elif bad=='invalid':r['invalid_inputs_rejected']=False
    with pytest.raises(ValueError):validate(r)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Requires CUDA; CPU is not GH200/A100 evidence')
def test_collected_cuda_layout_boundary_and_gradient_proof():
    result=check(torch.device('cuda'));validate(result)
