from copy import deepcopy
import math
import pytest
import torch
from torch import nn
from part_ev_sparse_code import coding,oracle as O,verification as V,health
from part_ev_sparse_code.model import build_model,nonzero_clone
from part_ev_sparse_code.fixtures import batch
from part_ev_state_compare.model import state_branches

torch.set_num_threads(2)

def inputs(n=7,b=2):return V.values(batch(b,n),torch.device('cpu'))

def test_inventory_retained_initialization_no_alias_rng_and_controls():
    rng=torch.get_rng_state().clone();model=build_model(trim=False);assert torch.equal(rng,torch.get_rng_state())
    native=build_model('control',trim=False);expected=dict(native.named_parameters())
    assert sum(p.numel() for p in model.parameters())==2327478 and len(list(model.parameters()))==293
    assert len([m for m in model.modules() if isinstance(m,nn.BatchNorm1d)])==13
    assert len({id(p) for p in model.parameters()})==293
    for name,p in model.named_parameters():
        if name.endswith('coding.raw_dictionary'):assert torch.equal(p,expected[name.replace('coding.raw_dictionary','fc1.weight')])
        elif name.endswith('coding.threshold_raw'):torch.testing.assert_close(1e-4+torch.logaddexp(p,torch.zeros_like(p)),torch.full_like(p,.1))
        elif name.endswith('coding.step_raw'):assert torch.equal(p,torch.zeros_like(p))
        else:assert torch.equal(p,expected[name]),name
    assert all(not hasattr(b,'fc1') and not hasattr(b,'act') for b in model.mod.blocks)
    assert all(s.output.count_nonzero()==0 for s in state_branches(model))
    assert len(model.mod.cls_blocks)==2 and all(hasattr(b,'fc1') for b in model.mod.cls_blocks)
    for arm,count in [('diagonal',2327478),('one_step',2327470)]:
        control=build_model(arm,trim=False);assert sum(p.numel() for p in control.parameters())==count
        for name,p in control.named_parameters():
            ref=dict(model.named_parameters())[name]
            assert torch.equal(p,ref[:1] if name.endswith('step_raw') and arm=='one_step' else ref)
    from part_ev_sparse_code.controls import ffn_compute
    assert sum(p.numel() for p in ffn_compute().parameters())==3388326

@pytest.mark.parametrize('n',[1,2,3,7,65])
def test_independent_full_network_values_and_all_gradients(n):
    model=nonzero_clone(build_model(trim=False,checkpointed=False),618).double().eval()
    v=[x.double() if x.dtype!=torch.bool else x for x in inputs(n)]
    raw=V.geometry(v[2]);params={name:p.detach().clone().requires_grad_() for name,p in model.named_parameters()}
    params.update(dict(model.named_buffers()))
    with V.fixed_geometry(model,raw):actual=model(*v)
    reference,_=O.full(v[1],v[3][:,0],params,raw.double())
    torch.testing.assert_close(actual,reference,rtol=1e-8,atol=1e-10)
    w=torch.arange(1,11,dtype=torch.float64)/10
    ga=torch.autograd.grad((actual*w).sum(),tuple(model.parameters()))
    gr=torch.autograd.grad((reference*w).sum(),tuple(params[name] for name,_ in model.named_parameters()))
    for (name,_),a,b in zip(model.named_parameters(),ga,gr):torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9,msg=name)

def test_hand_offdiagonal_facilitation_and_diagonal_orthogonal():
    x=torch.ones(1,1,1,dtype=torch.float64);d=torch.ones(2,1,dtype=torch.float64,requires_grad=True)
    lam=torch.full((2,),.1,dtype=torch.float64);eta=torch.full((2,),.1,dtype=torch.float64)
    full,r=coding.finite_code(x,d,lam,eta);diag,_=coding.finite_code(x,d,lam,eta,mode='diagonal')
    torch.testing.assert_close(full,torch.full_like(full,.162));torch.testing.assert_close(diag,torch.full_like(diag,.171))
    g=torch.autograd.grad(full[0,0,0],r['c1'])[0];torch.testing.assert_close(g,torch.tensor([[[.9,-.1]]],dtype=torch.float64))
    d=torch.eye(2,dtype=torch.float64);x=torch.ones(1,1,2,dtype=torch.float64)
    a,_=coding.finite_code(x,d,lam,eta);b,_=coding.finite_code(x,d,lam,eta,mode='diagonal');assert torch.equal(a,b)
    d=torch.tensor([[1.,0.],[-.5,math.sqrt(.75)]],dtype=torch.float64);x=torch.tensor([[[1.,2.]]],dtype=torch.float64)
    a,_=coding.finite_code(x,d,lam,eta);b,_=coding.finite_code(x,d,lam,eta,mode='diagonal');assert (a>b).all()

def test_cubic_boundaries_preserve_zeros_and_identity_with_continuous_derivative():
    t=torch.tensor([-1e30,-1e-9,0.,1e-9,.005,.01-1e-9,.01,.01+1e-9,1e30],dtype=torch.float64,requires_grad=True)
    y=coding.turn_on(t)
    assert torch.equal(y>0,t>0) and torch.equal(y[t>=.01],t[t>=.01])
    torch.testing.assert_close(y,O.positive_part(t),rtol=1e-8,atol=1e-10)
    derivative=torch.autograd.grad(y.sum(),t)[0]
    expected=torch.where(t<=0,0.,torch.where(t>=.01,1.,400*t-30000*t.square()))
    torch.testing.assert_close(derivative,expected,rtol=1e-7,atol=1e-9)
    for boundary,slope in [(0.,0.),(.01,1.)]:
        for h in (-1e-9,1e-9):
            x=t.new_tensor(boundary)
            assert float((coding.turn_on(x+h)-coding.turn_on(x))/h)==pytest.approx(slope,abs=3e-7)
    # Exercise the two updates separately, including a second smoothing of c1.
    d=t.new_ones(1,1);lam=t.new_tensor([.1])
    for steps in ([.1,0.],[0.,.1]):
        x=t.new_tensor([.1-1e-7,.1,.1+1e-7,.15,.2,.2+1e-7]).view(-1,1,1).requires_grad_()
        out,raw=coding.finite_code(x,d,lam,t.new_tensor(steps))
        c1=O.positive_part(steps[0]*(x-.1))
        ref=O.positive_part(c1+steps[1]*(x-c1-.1))
        torch.testing.assert_close(raw['c1'],c1,rtol=1e-8,atol=1e-10)
        torch.testing.assert_close(out,ref,rtol=1e-8,atol=1e-10)
        torch.testing.assert_close(torch.autograd.grad(out.sum(),x)[0],torch.autograd.grad(ref.sum(),x)[0],rtol=1e-7,atol=1e-9)

@pytest.mark.parametrize('n',[1,2,3,7,17,65,97,128])
def test_core_masks_poison_permutations_duplicates_extremes_and_scaling(n):
    model=build_model(trim=False);module=model.mod.blocks[0].coding.double()
    g=torch.Generator().manual_seed(913+n);x=torch.randn((n,2,128),generator=g,dtype=torch.float64,requires_grad=True)
    valid=torch.ones(2,n,dtype=torch.bool)
    if n>1:valid[0,1::2]=False
    out,raw=module(x,valid,details=True);assert out[~valid.T].count_nonzero()==0
    poison=x.detach().clone();poison[~valid.T]=float('nan');torch.testing.assert_close(module(poison,valid),out)
    out.sum().backward();assert x.grad[~valid.T].count_nonzero()==0
    order=torch.randperm(n,generator=g);torch.testing.assert_close(module(x.detach()[order],valid[:,order]),out[order])
    ref,_=O.coding(x.detach(),module.raw_dictionary,module.threshold_raw,module.step_raw,valid);torch.testing.assert_close(out,ref,rtol=1e-8,atol=1e-10)
    doubled=x.detach()[:1].expand(2,-1,-1).clone();same=module(doubled,torch.ones(2,2,dtype=torch.bool));assert torch.equal(same[0],same[1])
    with torch.no_grad():module.raw_dictionary.mul_(1e-8)
    actual=module(x.detach(),valid);ref,_=O.coding(x.detach(),module.raw_dictionary,module.threshold_raw,module.step_raw,valid)
    torch.testing.assert_close(actual,ref,rtol=1e-8,atol=1e-10)

def test_dead_codes_and_signed_residual_cannot_be_mistaken_for_mechanism():
    model=build_model(trim=False);block=model.mod.blocks[0].double().eval()
    with torch.no_grad():block.coding.threshold_raw.fill_(1e6);block.fc2.bias.zero_()
    h=torch.randn(3,2,128,dtype=torch.float64);valid=torch.ones(2,3,dtype=torch.bool)
    code=block.coding(block.pre_fc_norm(h),valid);assert code.count_nonzero()==0
    update=block.ffn(h,valid);assert update.count_nonzero()==0
    restored=update+block.w_resid*h;assert torch.equal(restored,h) and (restored<0).any()
    with torch.no_grad():block.coding.raw_dictionary.zero_();block.coding.threshold_raw.fill_(-100.);block.coding.step_raw.copy_(torch.tensor([-100.,100.]))
    assert block.coding(h,valid).isfinite().all()
    with pytest.raises(FloatingPointError):block.coding(h.fill_(float('inf')),valid)

def test_eager_checkpoint_dropout_rng_bn_and_cache_lifecycle():
    model=build_model(trim=False);other=deepcopy(model)
    for block in other.mod.blocks:block.checkpointed=False
    x=inputs(65);results=[]
    for m in (model,other):
        torch.manual_seed(873);out=m(*x);bn={n:b.clone() for n,b in m.named_buffers()};out.square().sum().backward()
        assert all(torch.equal(b,bn[n]) for n,b in m.named_buffers())
        assert m._state_pair_cache.normalized is None and m._state_pair_cache.stem is None
        results.append((out,torch.get_rng_state().clone(),V.gradients(m)))
    a,b=results;assert torch.equal(a[1],b[1]);torch.testing.assert_close(a[0],b[0],rtol=2e-5,atol=2e-6)
    for n in a[2]:torch.testing.assert_close(a[2][n],b[2][n],rtol=2e-4,atol=2e-5,msg=n)

@pytest.mark.parametrize('n',[1,3,17,128])
def test_native_wrap_permutation_and_eval_public_domain(n):
    m=build_model(trim=False).eval();x=inputs(n);order=torch.randperm(n,generator=torch.Generator().manual_seed(99))
    with torch.no_grad():torch.testing.assert_close(m(*x),m(*[t[:,:,order] for t in x]),rtol=2e-5,atol=2e-6)
    bad=[t.clone() for t in x];bad[1][:,:,-1]=float('nan')
    with pytest.raises(FloatingPointError):m(*bad)
    bad=[t.clone() for t in x];bad[3]=bad[3].float()+.1
    with pytest.raises(ValueError):m(*bad)

def test_native_in_place_residual_and_code_boundary_half_dtype():
    # CPU-half is an integration diagnostic, never CUDA/GH200 admission.
    block=build_model(trim=False).mod.blocks[0].eval();x=torch.randn(3,2,128);valid=torch.ones(2,3,dtype=torch.bool);seen=[]
    handle=block.post_fc_norm.register_forward_pre_hook(lambda m,args:seen.append(args[0].dtype))
    with torch.autocast('cpu',dtype=torch.float16):update=block.ffn(x,valid)
    handle.remove();assert update.dtype==torch.float16 and seen==[torch.float16]
    update+=block.w_resid*x;assert update.dtype==torch.float16

def test_three_tied_dictionary_derivatives_sum_without_detachment():
    g=torch.Generator().manual_seed(783);d=torch.randn(5,3,generator=g,dtype=torch.float64,requires_grad=True)
    x=torch.randn(2,2,3,generator=g,dtype=torch.float64);lam=torch.full((5,),.01,dtype=torch.float64);eta=torch.tensor([.05,.06],dtype=torch.float64)
    out,_=coding.finite_code(x,d,lam,eta);actual=torch.autograd.grad(out.square().sum(),d)[0]
    da,dr,df=[d.detach().clone().requires_grad_() for _ in range(3)]
    a=torch.einsum('nbd,kd->nbk',x,da);c1=O.positive_part(eta[0]*(a-lam))
    reconstruction=torch.einsum('nbk,kd->nbd',c1,dr)
    f=torch.einsum('nbd,kd->nbk',x-reconstruction,df);t=c1+eta[1]*(f-lam)
    c2=O.positive_part(t);pieces=torch.autograd.grad(c2.square().sum(),(da,dr,df))
    assert all(p.norm()>1e-9 for p in pieces)
    torch.testing.assert_close(actual,sum(pieces),rtol=1e-7,atol=1e-9)

def test_near_zero_dictionary_sensitivity_and_coherent_overshoot_are_explicit():
    module=build_model(trim=False).mod.blocks[0].coding.double()
    with torch.no_grad():module.raw_dictionary.mul_(1e-8);module.threshold_raw.fill_(-20.)
    x=(torch.randn(2,2,128,generator=torch.Generator().manual_seed(808),dtype=torch.float64)*1000).requires_grad_();valid=torch.ones(2,2,dtype=torch.bool)
    out=module(x,valid);ref,_=O.coding(x,module.raw_dictionary,module.threshold_raw,module.step_raw,valid)
    assert out.count_nonzero()>0
    ga=torch.autograd.grad(out.square().sum(),module.raw_dictionary,retain_graph=True)[0]
    gr=torch.autograd.grad(ref.square().sum(),module.raw_dictionary)[0]
    torch.testing.assert_close(ga,gr,rtol=1e-7,atol=1e-9)
    d=torch.ones(512,1,dtype=torch.float64);x=torch.ones(1,1,1,dtype=torch.float64);lam=torch.full((512,),.1,dtype=torch.float64);eta=torch.full((2,),.1,dtype=torch.float64)
    _,raw=coding.finite_code(x,d,lam,eta)
    energy=.5*(x-raw['c1']@d).square().sum()+(raw['c1']*lam).sum()
    assert energy>.5*x.square().sum()  # Bounded eta is not a descent certificate.

def test_native_ffn_standin_proves_integration_without_modifying_native_forward():
    from weaver.nn.model.ParticleTransformer import ParticleTransformer
    native=build_model('control',trim=False).eval();candidate=build_model(trim=False,checkpointed=False).eval()
    class NativeFFN(nn.Module):
        def __init__(self,b):super().__init__();self.linear=deepcopy(b.fc1);self.activation=deepcopy(b.act)
        def forward(self,u,valid,**kw):return self.activation(self.linear(u))
    for i,block in enumerate(candidate.mod.blocks):block.coding=NativeFFN(native.mod.blocks[i])
    assert candidate.mod.forward.__func__ is ParticleTransformer.forward
    for n in (3,7):
        x=inputs(n)
        with torch.no_grad():torch.testing.assert_close(candidate(*x),native(*x),rtol=2e-5,atol=2e-6)

def test_new_map_has_no_cross_jet_reduction_and_independent_jet_permutations():
    module=build_model(trim=False).mod.blocks[0].coding.double()
    x=torch.randn(7,2,128,generator=torch.Generator().manual_seed(453),dtype=torch.float64,requires_grad=True)
    valid=torch.ones(2,7,dtype=torch.bool);out=module(x,valid)
    gradient=torch.autograd.grad(out[:,0].sum(),x)[0]
    assert gradient[:,1].count_nonzero()==0 and gradient[:,0].norm()>0
    orders=[torch.tensor([6,2,0,1,4,5,3]),torch.tensor([3,5,1,6,2,0,4])]
    permuted=torch.stack([x.detach()[order,b] for b,order in enumerate(orders)],1)
    ref=torch.stack([out.detach()[order,b] for b,order in enumerate(orders)],1)
    torch.testing.assert_close(module(permuted,valid),ref,rtol=1e-8,atol=1e-10)
