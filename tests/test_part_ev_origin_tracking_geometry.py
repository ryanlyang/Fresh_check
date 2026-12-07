from dataclasses import replace
import numpy as np
import pytest
import torch
from part_ev_origin_tracking.geometry import measurements,position,physical,residual,asinc,positive_c2
from part_ev_origin_tracking.oracle import helix_root
from part_ev_origin_tracking.runtime import fixed_batch,tensors

torch.set_num_threads(1)


def fixture(n=7):
    values,_=tensors(fixed_batch(1,n),torch.device('cpu'))
    return values,measurements(values[1],values[2],values[3][:,0])


@pytest.mark.parametrize('curvature',[-.0057,-1e-9,0.,1e-9,.0057])
@pytest.mark.parametrize('vertex',[[.0,.0,.0],[.7,-.3,1.2],[-2.,.8,-3.],[19.,0.,0.]])
def test_independent_helix_reconstruction(vertex,curvature):
    v=torch.tensor(vertex,dtype=torch.float64);u=v.new_tensor([.6,.8,0.]);normal=v.new_tensor([.8,-.6,0.])
    fast,jac=physical(v,u,normal,v.new_tensor(.7),v.new_tensor(curvature))
    slow=helix_root(vertex,u,normal,.7,curvature)
    np.testing.assert_allclose(fast,slow,atol=1e-9,rtol=1e-9)
    auto=torch.autograd.functional.jacobian(lambda vv:physical(vv,u,normal,v.new_tensor(.7),v.new_tensor(curvature))[0],v)
    torch.testing.assert_close(jac,auto,atol=1e-12,rtol=1e-10)


def test_position_jacobian_and_fp64_zero_limit():
    for raw in ([0.,0.,0.],[.1,-.2,.3],[100.,-200.,300.]):
        w=torch.tensor(raw,dtype=torch.float64,requires_grad=True)
        v,j=position(w);assert v.norm()<20
        auto=torch.autograd.functional.jacobian(lambda x:position(x)[0],w)
        torch.testing.assert_close(j,auto,atol=1e-12,rtol=1e-10)
    z=torch.tensor([0.,1e-9,-1e-9,.001,-.001,.1],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(asinc,(z,),eps=1e-7,atol=1e-8,rtol=1e-6)


@pytest.mark.parametrize('mode',['ordinary','upper','lower','missing'])
def test_analytic_censored_jacobian_and_gradients(mode):
    values,m=fixture(4)
    if mode=='upper':m=replace(m,observed=torch.ones_like(m.observed))
    if mode=='lower':m=replace(m,observed=-torch.ones_like(m.observed))
    if mode=='missing':m=replace(m,usable=torch.zeros_like(m.usable))
    w=torch.tensor([[[.004,-.006,.008]]],dtype=torch.float64,requires_grad=True)
    r,j=residual(w,m)
    auto=torch.autograd.functional.jacobian(lambda value:residual(value,m)[0],w)
    torch.testing.assert_close(j[0,0],auto[0,0,:,:,0,0],atol=1e-10,rtol=1e-8)
    assert torch.autograd.gradcheck(lambda value:residual(value,m)[0],(w,),eps=1e-6,atol=1e-7,rtol=1e-5)


def test_censor_smooth_transition_and_compatible_saturation_zero_information():
    h=2**-12
    for x in (-1e-5,0.,h/4,h/2,h,2*h):
        v=torch.tensor(x,dtype=torch.float64,requires_grad=True);value,slope=positive_c2(v)
        torch.testing.assert_close(torch.autograd.grad(value,v)[0],slope,atol=1e-12,rtol=1e-12)
    values,m=fixture(3)
    m=replace(m,observed=torch.ones_like(m.observed))
    # Both predictions deeply saturated, therefore one-sided residual/J are 0.
    m=replace(m,u=torch.tensor([[[1.,0.,0.]]]*3).reshape(1,3,3).double(),
              normal=torch.tensor([[[0.,1.,0.]]]*3).reshape(1,3,3).double(),
              cot=torch.zeros(1,3,dtype=torch.float64),curvature=torch.zeros(1,3,dtype=torch.float64))
    r,j=residual(torch.tensor([[[0.,10.,10.]]],dtype=torch.float64),m)
    assert not r.any() and not j.any()


@pytest.mark.parametrize('channel,value',[(5,2.),(11,1.1),(13,-1.1),(12,-.1),(14,1.1),(11,float('nan'))])
def test_native_invalid_values_fail_not_repaired(channel,value):
    values,_=fixture();values[1][0,channel,0]=value
    with pytest.raises(FloatingPointError):measurements(values[1],values[2],values[3][:,0])


def test_wrapped_padding_error_endpoints_and_neutral_routes():
    values,_=fixture(7);values[3][...,4:]=False
    values[1][:,12,0]=0;values[1][:,14,0]=1;values[1][:,5,1]=0
    values[1][...,4:]=float('nan');values[2][...,4:]=float('nan')
    m=measurements(values[1],values[2],values[3][:,0])
    assert not m.eligible[0,0] and not m.eligible[0,1] and not m.eligible[0,4:].any()
    assert torch.isfinite(m.u).all() and torch.isfinite(m.scale).all()
    assert not m.usable[0,4:].any()


def test_gradients_through_measured_error_scale_not_detached():
    values,_=fixture(4);features=values[1].double().requires_grad_()
    # Select only interior error channels; charge/eligibility boundaries are
    # intentionally discrete and are not valid finite-difference targets.
    error=features[...,12:13,:].detach().requires_grad_()
    def fun(e):
        f=features.detach().clone();f[:,12:13]=e
        return measurements(f,values[2],values[3][:,0]).scale
    assert torch.autograd.gradcheck(fun,(error,),eps=1e-6,atol=1e-7,rtol=1e-5)


def test_rotational_observation_equivariance_not_lorentz_equivariance():
    values,m=fixture(5);angle=.73
    rot=torch.tensor([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]],dtype=torch.float64)
    w=torch.tensor([[[.02,-.01,.03]]],dtype=torch.float64)
    r,j=residual(w,m)
    mm=replace(m,u=m.u@rot.T,normal=m.normal@rot.T,jet_direction=m.jet_direction@rot.T)
    rr,jj=residual(w@rot.T,mm)
    torch.testing.assert_close(r,rr,atol=1e-12,rtol=1e-10)
    torch.testing.assert_close(j@rot.T,jj,atol=1e-10,rtol=1e-8)
