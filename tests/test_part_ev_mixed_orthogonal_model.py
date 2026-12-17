from copy import deepcopy
import math
import torch
import pytest
from torch import nn
from part_ev_mixed_orthogonal import transport as T,oracle as O,verification as V,health
from part_ev_mixed_orthogonal.model import build_model,nonzero_clone
from part_ev_mixed_orthogonal.core_checks import inputs
from part_ev_mixed_orthogonal.fixtures import batch
from part_ev_mixed_orthogonal.observations import collect

torch.set_num_threads(2)

def test_exact_inventory_slicing_initialization_rng_native_blocks_and_controls():
    from weaver.nn.model.ParticleTransformer import Block,ParticleTransformer
    before=torch.get_rng_state().clone();m=build_model(trim=False);assert torch.equal(before,torch.get_rng_state())
    ref=build_model('control',trim=False);native=dict(ref.state_dict())
    assert sum(p.numel() for p in m.parameters())==2298006 and len(list(m.parameters()))==293
    assert len({id(p) for p in m.parameters()})==293 and len([v for v in m.modules() if isinstance(v,nn.BatchNorm1d)])==13
    assert m.mod.forward.__func__ is ParticleTransformer.forward
    assert all(type(b) is Block and b.forward.__func__ is Block.forward for b in m.mod.blocks)
    rows=torch.cat((torch.arange(96),torch.arange(128,224),torch.arange(256,384)))
    rot=torch.cat((torch.arange(96,104),torch.arange(112,120),torch.arange(224,232),torch.arange(240,248)))
    for name,v in m.state_dict().items():
        if '.blocks.' in name and int(name.split('.')[2])>=4 and '.attn.attention.' in name:
            prefix=name.split('.attn.attention.')[0]+'.attn.attention.'
            if name.endswith('reference.in_proj_weight') or name.endswith('reference.in_proj_bias'):
                expected=native[name][rows].clone();expected[-32:]*=.5
            elif name.endswith('rotating_qk.weight'):expected=native[prefix+'reference.in_proj_weight'][rot]
            elif name.endswith('theta'):expected=torch.full_like(v,-math.log(2))
            elif name.endswith(('edge_projection','state.output')):expected=native[name][:6]
            else:expected=native[name]
        elif '.embed.heads.' in name and int(name.split('.heads.')[1].split('.')[0])>=4 and v.ndim:expected=native[name][:6]
        else:expected=native[name]
        assert torch.equal(v,expected),name
    assert m.mod.pair_embed.reference.out_dim==120
    assert [h[0].out_channels for h in m.mod.pair_embed.reference.embed.heads]==[8]*4+[6]*4
    for mode,count,tensors in [('damped',2298006,293),('signed',2298006,293),('identity',2281614,285)]:
        c=build_model(mode,trim=False);assert sum(p.numel() for p in c.parameters())==count and len(list(c.parameters()))==tensors
    assert len(m.mod.cls_blocks)==2

@pytest.mark.parametrize('n',[1,2,3,7,17,65,97,128])
def test_dense_action_gradients_properties_padding_permutations_and_no_cross_jet(n):
    raw,valid=inputs(n,817);xs=tuple(x.clone().requires_grad_() for x in raw)
    y,d=T.action(*xs[:3],valid,xs[3],details=True);expected,ref=O.transport(*xs[:3],valid,xs[3])
    torch.testing.assert_close(y,expected,rtol=1e-8,atol=1e-10)
    objective=torch.linspace(.1,1,y.numel(),dtype=y.dtype).reshape_as(y)
    ga=torch.autograd.grad((y*objective).sum(),xs,retain_graph=True);gr=torch.autograd.grad((expected*objective).sum(),xs)
    for a,b in zip(ga,gr):torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)
    for g in ga[:3]:assert g.masked_select(~valid[:,None,:,None]).count_nonzero()==0
    grad=torch.autograd.grad(y[0].square().sum(),xs[0])[0];assert grad[1].count_nonzero()==0
    assert y.masked_select(~valid[:,None,:,None]).count_nonzero()==0
    poisoned=[x.clone() for x in raw[:3]]
    for x in poisoned:x.masked_fill_(~valid[:,None,:,None],float('nan'))
    torch.testing.assert_close(T.action(*poisoned,valid,raw[3]),y)
    g=torch.Generator().manual_seed(n+19);orders=[torch.randperm(n,generator=g) for _ in range(2)]
    perm=[torch.stack([x[b,:,orders[b]] for b in range(2)]) for x in raw[:3]]
    vm=torch.stack([valid[b,orders[b]] for b in range(2)])
    torch.testing.assert_close(T.action(*perm,vm,raw[3]),torch.stack([y[b,:,orders[b]] for b in range(2)]))
    for bi,row in enumerate(ref['dense']):
        for hi,h in enumerate(row):
            s,c=h['S'],h['C'];eye=torch.eye(len(c),dtype=c.dtype)
            torch.testing.assert_close(s.T,-s,rtol=1e-8,atol=1e-10)
            torch.testing.assert_close(c.T@c,eye,rtol=1e-8,atol=1e-10)
            torch.testing.assert_close(c.sum(-1),torch.ones(len(c),dtype=c.dtype))
            indices=h['indices'];v=raw[2][bi,hi,indices];out=y[bi,hi,indices]
            torch.testing.assert_close(out.mean(0),v.mean(0));torch.testing.assert_close(out.T@out,v.T@v)
            torch.testing.assert_close(torch.linalg.svdvals(out),torch.linalg.svdvals(v),rtol=1e-8,atol=1e-10)
            if len(indices)<=2:torch.testing.assert_close(out,v,rtol=1e-8,atol=1e-10)
            else:assert (out-v).norm()>1e-8

@pytest.mark.parametrize('kind',['zero','equal','dependent','near_dependent','tiny','saturated','zero_values','duplicate'])
def test_degenerate_and_extreme_factors_defined_without_rank_branch(kind):
    raw,valid=inputs(7,2519);q,k,v,t=raw
    if kind=='zero':q.zero_();k.zero_()
    if kind=='equal':k=q.clone()
    if kind=='dependent':q[:,:,:,1:]=q[:,:,:,:1];k[:,:,:,1:]=k[:,:,:,:1]
    if kind=='near_dependent':k=q+1e-9*k
    if kind=='tiny':q*=1e-20;k*=1e-20
    if kind=='saturated':q*=1e20;k*=1e20;t.fill_(100.)
    if kind=='zero_values':v.zero_()
    if kind=='duplicate':q[:]=q[:,:,:1];k[:]=k[:,:,:1];v[:]=v[:,:,:1]
    y=T.action(q,k,v,valid,t);expected,_=O.transport(q,k,v,valid,t)
    torch.testing.assert_close(y,expected,rtol=1e-8,atol=1e-10)
    if kind in ('zero','equal','tiny','duplicate'):torch.testing.assert_close(y,torch.where(valid[:,None,:,None],v,0),rtol=1e-8,atol=1e-10)
    if kind=='zero_values':assert y.count_nonzero()==0
    q.fill_(float('inf'))
    with pytest.raises(FloatingPointError):T.action(q,k,v,valid,t)

def test_plane_orientation_damped_signed_controls_and_constant_mode():
    e=torch.tensor([1.,-1.,0.],dtype=torch.float64)/2**.5
    f=torch.tensor([1.,1.,-2.],dtype=torch.float64)/6**.5
    q=torch.atanh(.2*e).reshape(1,1,3,1);k=torch.atanh(.3*f).reshape_as(q)
    v=torch.stack((e,f),-1).reshape(1,1,3,2);valid=torch.ones(1,3,dtype=torch.bool);theta=torch.tensor([-.6931471805599453],dtype=torch.float64)
    y,raw=T.action(q,k,v,valid,theta,details=True)
    omega=float(raw['alpha'].item()*.2*.3/(3*raw['b'].item()**2));c=(1-omega**2/4)/(1+omega**2/4);s=omega/(1+omega**2/4)
    torch.testing.assert_close(y[0,0,:,0],c*e-s*f);torch.testing.assert_close(y[0,0,:,1],s*e+c*f)
    for mode in ('damped','signed'):
        out=T.action(q,k,v+2,valid,theta,mode=mode);expected,_=O.transport(q,k,v+2,valid,theta,mode=mode)
        torch.testing.assert_close(out,expected);torch.testing.assert_close(out.mean(-2),torch.full((1,1,2),2.,dtype=q.dtype))
        if mode=='damped':assert (out-2).norm()<v.norm()
        else:assert (out-2).norm()>v.norm()
    zero=T.action(q*0,k*0,v+2,valid,theta,mode='damped');torch.testing.assert_close(zero-2,v*9/11)
    b=torch.randn(7,7);symmetric=b+b.T;assert (symmetric-symmetric.T).count_nonzero()==0

@pytest.mark.parametrize('n',[3,7,65])
def test_independent_full_network_and_all_parameter_gradients(n):
    m=nonzero_clone(build_model(trim=False,checkpointed=False),618).double().eval()
    raw=batch(2,n,seed=618);x=V.values(raw,torch.device('cpu'),torch.float64);geo=V.geometry(x[2])
    p={name:t.detach().clone().requires_grad_() for name,t in m.named_parameters()};p.update(dict(m.named_buffers()))
    with V.fixed_geometry(m,geo):actual=m(*x)
    expected,_=O.full(x[1],x[3][:,0],p,geo.double());torch.testing.assert_close(actual,expected,rtol=1e-8,atol=1e-10)
    w=torch.arange(1,11,dtype=torch.float64)/10
    ga=torch.autograd.grad((actual*w).sum(),tuple(m.parameters()));gr=torch.autograd.grad((expected*w).sum(),tuple(p[n] for n,_ in m.named_parameters()))
    for (name,_),a,b in zip(m.named_parameters(),ga,gr):
        torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9,msg=name)
        if n>=7:assert a.norm()>1e-12,name

def test_native_six_head_probability_dropout_value_EV_State_and_bias_once(monkeypatch):
    from torch.nn import functional as F
    torch.manual_seed(719);native=nonzero_clone(build_model('control',trim=False),618).mod.blocks[4].attn.attention.double().train()
    mixed=nonzero_clone(build_model(trim=False),618).mod.blocks[4].attn.attention.double().train()
    # Remove the other two output columns in this mathematical control only.
    with torch.no_grad():native.reference.out_proj.weight[:,96:]=0;mixed.reference.out_proj.weight[:,96:]=0
    g=torch.Generator().manual_seed(621);n,b=7,2;x=torch.randn(n,b,128,generator=g,dtype=torch.float64,requires_grad=True)
    stem=torch.randn(b,64,n,n,generator=g,dtype=torch.float64);valid=torch.ones(b,n,dtype=torch.bool);valid[1,-2:]=False
    stem=torch.where(valid[:,None,:,None]&valid[:,None,None,:],stem,0)
    native.bind(stem,valid);mixed.bind(stem,valid)
    bias=torch.randn(b,8,n,n,generator=g,dtype=torch.float64);drop=(torch.rand(b,8,n,n,generator=g)>.1).double()/.9
    def injected(value,p=.5,training=True,inplace=False):
        assert value.ndim==3 and value.shape[0] in (b*8,b*6)
        h=value.shape[0]//b;return value*drop[:,:h].reshape_as(value) if training else value
    monkeypatch.setattr(F,'dropout',injected)
    a,_=native(x,x,x,key_padding_mask=~valid,attn_mask=bias.reshape(b*8,n,n),need_weights=False)
    c,diagnostics=mixed.diagnostic(x,x,x,key_padding_mask=~valid,attn_mask=bias[:,:6].reshape(b*6,n,n),need_weights=False)
    assert diagnostics['conventional_weights'].shape==(b,6,n,n)
    assert diagnostics['operator']['U'].shape==(b,2,n,16)
    assert diagnostics['pair_value_heads'].shape==(b,6,n,16) and diagnostics['state_value_heads'].shape==(b,6,n,16)
    assert diagnostics['extra_joined_heads'].reshape(n,b,8,16)[:,:,6:].count_nonzero()==0
    torch.testing.assert_close(a[valid.T],c[valid.T],rtol=1e-8,atol=1e-10)
    ga=torch.autograd.grad(a[valid.T].square().sum(),x,retain_graph=True)[0];gb=torch.autograd.grad(c[valid.T].square().sum(),x)[0]
    torch.testing.assert_close(ga,gb,rtol=1e-7,atol=1e-9)

def test_checkpoint_rng_native_BNs_health_once_and_pair_cleanup():
    a=build_model(trim=False).train();b=deepcopy(a)
    for block in b.mod.blocks[4:]:block.attn.attention.checkpointed=False
    x=V.values(batch(2,65),torch.device('cpu'));rows=[]
    for m in (a,b):
        torch.manual_seed(776)
        with collect() as sampled:
            logits=m(*x);bn={n:v.clone() for n,v in m.named_buffers()};logits.square().sum().backward()
        assert set(sampled['blocks'])=={'4','5','6','7'}
        for sample in sampled['blocks'].values():health.validate_sample(sample)
        assert all(torch.equal(v,bn[n]) for n,v in m.named_buffers())
        assert m._state_pair_cache.stem is None and m.mod.pair_embed._trimmed_mask is None
        assert all(block.attn._bias is None and block.attn.attention._relation_stem is None for block in m.mod.blocks)
        rows.append((logits,V.gradients(m),torch.get_rng_state().clone()))
    torch.testing.assert_close(rows[0][0],rows[1][0],rtol=2e-5,atol=2e-6);assert torch.equal(rows[0][2],rows[1][2])
    for name in rows[0][1]:torch.testing.assert_close(rows[0][1][name],rows[1][1][name],rtol=2e-4,atol=2e-5)


def test_rank_deficient_values_well_separated_spectrum_and_zero_strength():
    raw,valid=inputs(17,293);valid.fill_(True)
    g=torch.Generator().manual_seed(213);basis=torch.linalg.qr(torch.randn(17,16,generator=g,dtype=torch.float64)).Q
    spectrum=torch.tensor([16.,8.,4.,2.,1.,.5,.25,.125]+[0.]*8,dtype=torch.float64)
    v=(basis*spectrum).expand(2,2,-1,-1).clone();q,k,_,theta=raw
    y=T.action(q,k,v,valid,theta)
    torch.testing.assert_close(torch.linalg.svdvals(y),spectrum.expand(2,2,-1),rtol=1e-8,atol=1e-10)
    assert torch.linalg.matrix_rank(y,atol=1e-10,rtol=0).eq(8).all()
    torch.testing.assert_close(T.action(q,k,v,valid,torch.full_like(theta,-1000)),v,rtol=0,atol=0)


def test_full_cpu_half_precision_scopes_backward_and_boundary_are_diagnostic_only():
    from part_ev_mixed_orthogonal.precision import audit_precision,backward_phase
    m=nonzero_clone(build_model(trim=False),618).eval();x=V.values(batch(2,7),torch.device('cpu'))
    with audit_precision(m,expected_dtype=torch.float16) as trace,collect() as sampled:
        with torch.autocast('cpu',dtype=torch.float16):y=m(*x)
        with backward_phase():y.float().square().sum().backward()
    assert y.dtype==torch.float16 and trace['passed']
    for sample in sampled['blocks'].values():
        assert sample['q'].dtype==torch.float16 and sample['Y'].dtype==torch.float32 and sample['returned'].dtype==torch.float16
        health.validate_sample(sample)
    for block in m.mod.blocks[4:]:assert block.attn.attention.theta.grad.norm()>0


def test_exception_clears_bound_pairs_and_cache_without_destroying_hooks(monkeypatch):
    m=build_model(trim=False);x=V.values(batch(2,7),torch.device('cpu'))
    def fail(*args,**kwargs):raise RuntimeError('injected pure core failure')
    with monkeypatch.context() as patch:
        patch.setattr(m.mod.blocks[5].attn.attention,'core',fail)
        with pytest.raises(RuntimeError,match='injected'):m(*x)
    assert m._state_pair_cache.stem is None and m.mod.pair_embed._trimmed_mask is None
    assert all(b.attn._bias is None and b.attn.attention._relation_stem is None for b in m.mod.blocks)
    assert m(*x).isfinite().all()


@pytest.mark.parametrize('mode,tensors',[('damped',293),('signed',293),('identity',285)])
def test_mechanism_controls_integrate_through_classification_with_active_gradients(mode,tensors):
    m=nonzero_clone(build_model(mode,trim=False,checkpointed=True),618).train()
    x=V.values(batch(2,7),torch.device('cpu'));torch.manual_seed(293)
    logits=m(*x);assert logits.shape==(2,10) and logits.isfinite().all()
    logits.square().sum().backward()
    assert len(list(m.parameters()))==tensors
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0 for p in m.parameters())
    if mode=='identity':assert all(not hasattr(b.attn.attention,'theta') and not hasattr(b.attn.attention,'rotating_qk') for b in m.mod.blocks[4:])
