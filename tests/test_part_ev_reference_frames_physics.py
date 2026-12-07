import math
import pytest
import torch
from part_ev_reference_frames.geometry import prepare,construct,smooth_weight,boost
from part_ev_reference_frames.oracle import matrix_boost,minkowski,scalar_pair_features
from part_ev_reference_frames.features import FrameBundle,pair_features,FrameStage
from part_ev_reference_frames.config import PHYS

def fixture():
    return torch.tensor([[[1.,-.5,.2],[.2,.3,-.1],[.1,-.2,.5],[2.,1.5,1.]]],dtype=torch.double)

def coefficients(valid,first=None):
    first=torch.tensor([[.2,.7,.4]],dtype=torch.double,device=valid.device) if first is None else first
    return torch.stack((first,1-first),1).masked_fill(~valid[:,None],0)

def test_matrix_oracle_mass_and_observer_rest():
    v=fixture();p=prepare(v,torch.ones(1,3,dtype=torch.bool));core=construct(p,coefficients(p.valid))
    reference=matrix_boost(p.q,core.beta)
    torch.testing.assert_close(core.e,reference[:,:,:,0],rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(core.k,reference[:,:,:,1:],rtol=1e-9,atol=1e-10)
    norm=minkowski(torch.cat((core.e[:,:,:,None],core.k),3),torch.cat((core.e[:,:,:,None],core.k),3))
    torch.testing.assert_close(norm,minkowski(p.q,p.q)[:,None].expand_as(norm),rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(minkowski(core.u,core.u),torch.ones(1,2,dtype=torch.double),rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(core.C.sum(1),p.q.sum(1),rtol=1e-12,atol=1e-12)
    assert core.healthy.all() and core.gamma.max()<=1024 and (core.w==1).all()
    for r in range(2):
        rest=matrix_boost(core.C[:,r:r+1],core.beta[:,r:r+1])
        torch.testing.assert_close(rest[0,0,0,1:],torch.zeros(3,dtype=torch.double),rtol=1e-9,atol=1e-10)
    for r in range(2):
        args=(core.ell[:,r],core.z[:,r],core.direction[:,r],core.availability[:,r],core.h[:,r],core.c[:,r],core.globals[:,r],p.valid,core.active)
        actual,_,healthy=pair_features(*args,start=0,stop=3)
        torch.testing.assert_close(actual,scalar_pair_features(core,p,r),rtol=1e-9,atol=1e-10);assert healthy

@pytest.mark.parametrize('kind',['zero','collinear','rest','tiny','unsupported','roundoff','masked'])
def test_degeneracies_proxy_and_exact_disabled_paths(kind):
    v=fixture();valid=torch.ones(1,3,dtype=torch.bool)
    if kind=='zero':v.zero_()
    if kind=='collinear':v[:,:3]=0;v[:,0]=1;v[:,3]=1
    if kind=='rest':v[:,:3]=0
    if kind=='tiny':v*=1e-20
    if kind=='unsupported':v[0,3,0]=.1
    if kind=='roundoff':v[0,:,0]=torch.tensor([1.,0,0,1.-1e-6])
    if kind=='masked':valid[0,1]=False;v[0,:,1]=float('nan')
    saved=v.clone();p=prepare(v,valid);core=construct(p,coefficients(valid))
    assert core.healthy.all() and torch.isfinite(core.globals).all()
    torch.testing.assert_close(v,saved,equal_nan=True)
    if kind in ('zero','tiny','unsupported'):assert not p.active.any()
    if kind=='unsupported':
        assert p.unsupported.all() and not p.lifted.any()
        assert p.proxy[0,0,0]==v[0,3,0]
    if kind=='roundoff':assert p.lifted.any() and not p.unsupported.any()
    if kind=='collinear':assert (core.w==0).all() and (core.gamma==1).all()

@pytest.mark.parametrize('rho',[PHYS['rho_lo']*.99,PHYS['rho_lo'],(PHYS['rho_lo']+PHYS['rho_hi'])/2,PHYS['rho_hi'],PHYS['rho_hi']*1.01])
def test_high_boost_and_transition_bounds(rho):
    beta=math.sqrt(1-rho);v=torch.tensor([[[beta,beta,beta],[0.,0.,0.],[0.,0.,0.],[1.,1.,1.]]],dtype=torch.double)
    p=prepare(v,torch.ones(1,3,dtype=torch.bool));core=construct(p,coefficients(p.valid))
    assert core.healthy.all() and core.gamma.max()<=1024.001
    actual=torch.cat((core.e[:,:,:,None],core.k),3);ref=matrix_boost(p.q,core.beta)
    torch.testing.assert_close(actual,ref,rtol=1e-9,atol=1e-10)
    mass_error=(minkowski(actual,actual)-minkowski(p.q,p.q)[:,None]).abs()
    bound=128*torch.finfo(torch.double).eps*torch.maximum(torch.ones_like(core.gamma),core.gamma.square())[:,:,None]*p.q.square().sum(2)[:,None]+1e-12
    assert (mass_error<=bound).all()
    observer=torch.cat((torch.ones_like(core.gamma)[:,:,None],core.beta),2)
    for f in (0,1):
        rest=matrix_boost(observer[:,f:f+1],core.beta[:,f:f+1])
        torch.testing.assert_close(rest[0,0,0,1:],torch.zeros(3,dtype=torch.double),rtol=1e-9,atol=1e-10)

def test_gradcheck_composites_boost_features_and_momentum():
    v=fixture().requires_grad_();first=torch.tensor([[.2,.7,.4]],dtype=torch.double,requires_grad=True)
    def fn(v,c):
        p=prepare(v,torch.ones(1,3,dtype=torch.bool));core=construct(p,coefficients(p.valid,c))
        return torch.cat((core.e.flatten(),core.k.flatten(),core.z.flatten(),core.direction.flatten(),core.h.flatten(),core.globals.flatten()))
    assert torch.autograd.gradcheck(fn,(v,first),fast_mode=True)

def test_smoothstep_endpoint_and_interior_derivatives():
    low,high=PHYS['rho_lo'],PHYS['rho_hi'];r=torch.tensor([low,high,(low+high)/2],dtype=torch.double,requires_grad=True)
    w=smooth_weight(r);g=torch.autograd.grad(w.sum(),r)[0]
    torch.testing.assert_close(w,torch.tensor([0.,1.,.5],dtype=torch.double));assert g[0]==0 and g[1]==0 and g[2]>0

def test_fatal_valid_input_flags_and_singleton():
    for value in (-1.,float('nan'),float('inf')):
        v=fixture();v[0,3,0]=value;p=prepare(v,torch.ones(1,3,dtype=torch.bool));assert not p.healthy.all()
    p=prepare(fixture(),torch.tensor([[0,1,0]],dtype=torch.bool));assert not p.active.any()


def test_fixed_assignment_physics_rescaling_rotation_and_frame_exchange():
    valid=torch.ones(1,3,dtype=torch.bool);v=fixture();c=coefficients(valid)
    base=construct(prepare(v,valid),c)
    for scale in (.001,1000.):
        scaled=construct(prepare(v*scale,valid),c)
        for name in ('z','ell','h','globals','direction','availability'):
            torch.testing.assert_close(getattr(base,name),getattr(scaled,name),rtol=1e-9,atol=1e-10)
    # Proper spatial rotation, not a claim of full model Lorentz equivariance.
    rotation=torch.tensor([[0.,-1,0],[1,0,0],[0,0,1]],dtype=torch.double)
    rotated=v.clone();rotated[:,:3]=rotation@v[:,:3]
    frame=construct(prepare(rotated,valid),c)
    torch.testing.assert_close(frame.k,base.k@rotation.T,rtol=1e-9,atol=1e-10)
    for name in ('z','ell','h','globals','availability'):
        torch.testing.assert_close(getattr(base,name),getattr(frame,name),rtol=1e-9,atol=1e-10)
    exchanged=construct(prepare(v,valid),c.flip(1))
    for name in ('C','beta','gamma','u','rho','rhoC','e','k','S','z','ell','direction','availability','h','globals'):
        torch.testing.assert_close(getattr(exchanged,name),getattr(base,name).flip(1),rtol=1e-9,atol=1e-10)


def test_zero_spatial_momentum_has_finite_zero_subgradient():
    v=fixture();v[:,:3]=0;v.requires_grad_();valid=torch.ones(1,3,dtype=torch.bool)
    core=construct(prepare(v,valid),coefficients(valid))
    loss=core.direction.square().sum()+core.availability.sum()+core.h.sum()+core.z.square().sum()
    grad=torch.autograd.grad(loss,v)[0]
    assert grad.isfinite().all() and torch.equal(grad[:,:3],torch.zeros_like(grad[:,:3]))


def test_pair_features_directed_order_holes_and_self_distance():
    valid=torch.tensor([[True,False,True]]);p=prepare(fixture(),valid);f=construct(p,coefficients(valid))
    phi,pair,healthy=pair_features(f.ell[:,0],f.z[:,0],f.direction[:,0],f.availability[:,0],f.h[:,0],f.c[:,0],f.globals[:,0],valid,f.active,start=0,stop=3)
    assert healthy and not pair[:,1].any() and not pair[:,:,1].any()
    assert torch.equal(phi[0,torch.arange(3),torch.arange(3),4],torch.zeros(3,dtype=phi.dtype))
    assert phi[0,0,2,0]==phi[0,2,0,1] and phi[0,0,2,2]==-phi[0,2,0,2]
    assert not torch.equal(phi[0,0,2],phi[0,2,0])


def test_finite_but_overflowing_derived_input_is_not_accepted_as_inactive():
    v=fixture();v[:,3]=1e308
    assert not prepare(v,torch.ones(1,3,dtype=torch.bool)).healthy.all()
