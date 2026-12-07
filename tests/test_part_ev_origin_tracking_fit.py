from dataclasses import replace
import pytest
import torch
from part_ev_origin_tracking.geometry import measurements,residual
from part_ev_origin_tracking.fitting import fit,tangent,deleted,support,solve,bounded_step
from part_ev_origin_tracking.oracle import finite_fit,explicit_tangent,scalar_residual,nonlinear_fit
from part_ev_origin_tracking.runtime import fixed_batch,tensors

torch.set_num_threads(1)


def fixture(n=4):
    values,_=tensors(fixed_batch(1,n),torch.device('cpu'))
    m=measurements(values[1],values[2],values[3][:,0])
    logits=torch.linspace(-.15,.2,n*6,dtype=torch.float64).reshape(1,n,6).requires_grad_()
    return m,logits


def test_finite_program_values_and_all_logits_gradients_independent_autograd_oracle():
    m,logits=fixture();a,b=fit(logits,m);aa,bb=finite_fit(logits,m)
    torch.testing.assert_close(a,aa,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(b,bb,atol=1e-9,rtol=1e-8)
    g=torch.autograd.grad(a.square().sum()+b.square().sum(),logits)[0]
    gg=torch.autograd.grad(aa.square().sum()+bb.square().sum(),logits)[0]
    torch.testing.assert_close(g,gg,atol=1e-8,rtol=1e-6)
    assert torch.isfinite(g).all() and g.abs().min()>0


def test_deleted_tangent_values_and_gradients_explicit_others_rebuild():
    m,logits=fixture();w,a=fit(logits,m);weights=a[...,:4].transpose(1,2)
    t=tangent(w,weights,m);fast=deleted(w,weights,m,t,tile=2,checkpointed=True)
    refs=[];eye=torch.eye(3,dtype=torch.float64)
    for row in range(4):
        g,b=explicit_tangent(w,weights,m,exclude=row)
        eta=.001+.001*t['g'].diagonal(dim1=-2,dim2=-1).sum(-1)/3
        minus=w+bounded_step(torch.linalg.solve(g+(.001+eta)[...,None,None]*eye,-b))
        refs.append(torch.stack([scalar_residual(minus[0,k],m,0,row) for k in range(4)])[None])
    slow=torch.stack(refs,dim=2)
    torch.testing.assert_close(fast,slow,atol=1e-9,rtol=1e-8)
    g=torch.autograd.grad(fast.square().mean(),logits,retain_graph=True)[0]
    gg=torch.autograd.grad(slow.square().mean(),logits)[0]
    torch.testing.assert_close(g,gg,atol=1e-8,rtol=1e-6)


def test_finite_fit_gradcheck_and_observation_gradient():
    m,logits=fixture(3)
    assert torch.autograd.gradcheck(lambda x:fit(x,m)[0],(logits,),eps=1e-6,atol=1e-7,rtol=1e-5)
    observed=m.observed.clone().requires_grad_();mm=replace(m,observed=observed)
    w,a=fit(logits,mm);g=torch.autograd.grad(w.square().sum()+a.square().sum(),observed)[0]
    assert torch.isfinite(g).all() and g.abs().max()>0


def test_nonlinear_reference_is_not_finite_or_deleted_tangent_equality():
    m,logits=fixture();w,a=fit(logits,m);weights=a[0,:,0].detach()
    full=nonlinear_fit(m,weights);loo=nonlinear_fit(m,weights,exclude=0)
    assert full['gradient_norm']<1e-5 and loo['gradient_norm']<1e-5
    t=tangent(w,a[...,:4].transpose(1,2),m)
    local=deleted(w,a[...,:4].transpose(1,2),m,t,checkpointed=False)[0,0,0]
    nonlinear=scalar_residual(torch.tensor(loo['w']),m,0,0)
    # Record a real approximation gap, not "LOO independence" or convergence.
    assert torch.isfinite(local-nonlinear).all() and (local-nonlinear).abs().max()>1e-10


@pytest.mark.parametrize('n',[1,2,3,7,17,128])
@pytest.mark.parametrize('kind',['ordinary','parallel','missing','neutral','duplicate'])
def test_degenerate_support_health_and_checkpoint_lifetimes(n,kind):
    m,logits=fixture(n)
    if kind=='parallel':
        m=replace(m,u=m.u[:,:1].expand_as(m.u),normal=m.normal[:,:1].expand_as(m.normal),
                  cot=m.cot[:,:1].expand_as(m.cot),curvature=m.curvature[:,:1].expand_as(m.curvature))
    if kind=='missing':m=replace(m,usable=torch.zeros_like(m.usable),eligible=torch.zeros_like(m.eligible))
    if kind=='neutral':m=replace(m,eligible=torch.zeros_like(m.eligible),usable=torch.zeros_like(m.usable))
    if kind=='duplicate':
        m=replace(m,**{key:getattr(m,key)[:,:1].expand_as(getattr(m,key)) for key in
            ('u','normal','cot','curvature','observed','scale','usable','eligible','valid')})
    w,a=fit(logits,m);t=tangent(w,a[...,:4].transpose(1,2),m)
    gate=support(w,a,m,t)[-1];r=deleted(w,a[...,:4].transpose(1,2),m,t,tile=3)
    g=torch.autograd.grad(w.square().sum()+r.square().mean()+gate.sum(),logits)[0]
    assert torch.isfinite(g).all()
    if kind in ('missing','neutral') or n<3:assert not gate.any()
    if kind in ('parallel','duplicate'):assert gate.max()<1e-8


def test_non_spd_and_nonfinite_solve_no_silent_repair():
    for matrix in (-torch.eye(3,dtype=torch.float64),torch.full((3,3),float('nan'),dtype=torch.float64)):
        with pytest.raises(FloatingPointError):solve(matrix,torch.ones(3,dtype=torch.float64))
