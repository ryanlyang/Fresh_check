from copy import deepcopy
import math
import torch
import pytest
from part_ev_measurement_axial import oracle as O
from part_ev_measurement_axial.model import build_model
from part_ev_measurement_axial.fixtures import batch,dropout_masks
from part_ev_measurement_axial.inputs import mixing_matrix,canonical
from part_ev_measurement_axial.pairs import PairEncoder

torch.set_num_threads(2)

def values(n=7,b=2):
    x=batch(b,n)
    return [x[0][k] for k in ('pf_points','pf_features','pf_vectors','pf_mask')]

def test_inventory_initialization_controls():
    state=torch.get_rng_state().clone();m=build_model(trim=False)
    assert torch.equal(state,torch.get_rng_state())
    assert sum(p.numel() for p in m.parameters())==2539618
    assert len(list(m.parameters()))==595
    assert len([x for x in m.modules() if isinstance(x,torch.nn.BatchNorm1d)])==12
    assert len({id(p) for p in m.parameters()})==595
    assert sum(p.numel() for p in build_model('identity').parameters())==2474082
    identity=build_model('identity')
    for name,p in m.named_parameters():
        other=dict(identity.named_parameters())[name]
        torch.testing.assert_close(other,p[128:] if '.family.qkv.weight' in name else p,rtol=0,atol=0)
    from part_ev_measurement_axial.controls import parameter_capacity
    assert sum(p.numel() for p in parameter_capacity().parameters())==2538806
    c=mixing_matrix(True);torch.testing.assert_close(c@c.T,torch.eye(23,dtype=torch.float64),atol=1e-12,rtol=1e-12)
    mixed=build_model('mixed');assert list(m.state_dict())==list(mixed.state_dict())
    for n,p in m.named_parameters():assert torch.equal(p,dict(mixed.named_parameters())[n])
    from part_ev_fullscale.model import reference_config
    from weaver.nn.model.ParticleTransformer import ParticleTransformer
    with torch.random.fork_rng():
        torch.manual_seed(101);native=ParticleTransformer(**reference_config())
    for a,b in zip(m.cls_blocks.parameters(),native.cls_blocks.parameters()):assert torch.equal(a,b)

@pytest.mark.parametrize('n',[1,2,3,7])
def test_full_independent_fp64_values_and_gradients(n):
    m=build_model(trim=False,checkpointed=False).double().eval();v=values(n)
    v=[t.double() if t.dtype!=torch.bool else t for t in v]
    geo=PairEncoder.geometry(v[2],v[3][:,0])
    s={k:t.detach().clone().requires_grad_(t.requires_grad) for k,t in m.named_parameters()}
    s.update({k:t.detach().clone() for k,t in m.named_buffers()})
    actual,states,fused=m.forward_core(*v,return_states=True,fixed_geometry=geo)
    expected,refs,ref_fused=O.full(*v[:3],v[3][:,0],s,geo)
    torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-8)
    torch.testing.assert_close(fused,ref_fused,atol=1e-10,rtol=1e-8)
    for a,b in zip(states,refs):torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-8)
    weights=torch.arange(1,11,dtype=torch.float64)/10
    ga=torch.autograd.grad((actual*weights).sum(),tuple(m.parameters()))
    gb=torch.autograd.grad((expected*weights).sum(),tuple(s[n] for n,_ in m.named_parameters()))
    for (name,_),a,b in zip(m.named_parameters(),ga,gb):torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-7,msg=name)

def test_pair_geometry_packing_running_stats_and_gradients():
    m=build_model(trim=False).double();v=values(7);valid=v[3][:,0];valid[0,1]=False
    geo=m.pair.geometry(v[2],valid);ind=O.geometry(v[2],valid)
    torch.testing.assert_close(geo[0],ind[0],atol=2e-6,rtol=2e-5)
    s={k:t.clone() for k,t in m.state_dict().items()}
    z,bias=m.pair(v[2],valid)
    rz,rb,updates=O.pair(geo[0].double(),geo[1],2,7,s,training=True)
    torch.testing.assert_close(z,rz,atol=1e-10,rtol=1e-8);torch.testing.assert_close(bias,rb,atol=1e-10,rtol=1e-8)
    for name,value in updates.items():torch.testing.assert_close(m.state_dict()[name],value,atol=1e-10,rtol=1e-8)
    for bn in [x for x in m.pair.modules() if isinstance(x,torch.nn.BatchNorm1d)]:assert int(bn.num_batches_tracked)==1
    assert m.pair.last_packing['pairs']==sum(int(n*(n+1)//2) for n in valid.sum(-1))
    assert z[0,1].count_nonzero()==0 and z[0,:,1].count_nonzero()==0

@pytest.mark.parametrize('n',[1,2,3,7,17,65,97,128])
def test_padding_holes_permutations_duplicates_and_singletons(n):
    m=build_model(trim=False).eval();v=values(n)
    with torch.no_grad():
        expected=m(*v)
        order=torch.randperm(n,generator=torch.Generator().manual_seed(700+n))
        perm=[t[:,:,order] for t in v]
        torch.testing.assert_close(m(*perm),expected,atol=2e-6,rtol=2e-5)
        poison=[t.clone() for t in v]
        for t in poison[:3]:t.masked_fill_(~v[3],float('nan'))
        torch.testing.assert_close(m(*poison),expected,atol=2e-6,rtol=2e-5)
        duplicate=[t[:,:,:1].expand(-1,-1,2).clone() for t in v]
        duplicate[3].fill_(True);assert m(*duplicate).isfinite().all()

def test_checkpoint_nested_rng_bn_and_injected_dense_reference():
    m=build_model(trim=False,checkpointed=True);other=deepcopy(m);other.checkpointed=False
    v=values(7);mask=dropout_masks(2,7,dtype=torch.float32)
    initial=torch.get_rng_state().clone()
    a=m.forward_core(*v,masks=mask);before={n:b.clone() for n,b in m.named_buffers()}
    a.square().sum().backward();end=torch.get_rng_state().clone()
    for n,b in m.named_buffers():assert torch.equal(b,before[n])
    torch.set_rng_state(initial);b=other.forward_core(*v,masks=mask);b.square().sum().backward()
    assert torch.equal(end,torch.get_rng_state())
    torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    for (n,p),(_,q) in zip(m.named_parameters(),other.named_parameters()):torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=2e-4,msg=n)
    # Actual unfixed dropout, including nested tile checkpoint restoration.
    m.zero_grad();other.zero_grad();torch.manual_seed(481);a=m(*v);a.sum().backward();end=torch.get_rng_state().clone()
    torch.manual_seed(481);b=other(*v);b.sum().backward();assert torch.equal(end,torch.get_rng_state())
    torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    for (n,p),(_,q) in zip(m.named_parameters(),other.named_parameters()):torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=2e-4,msg=n)

def test_cross_family_influence_without_pair_routes():
    m=build_model(trim=False).double().eval();stage=m.stages[0]
    h=torch.randn(2,3,4,64,dtype=torch.float64,requires_grad=True)
    valid=torch.ones(2,3,dtype=torch.bool)
    u=stage.normalized(h,stage.family_norm,valid)
    after=h+stage.family(u,valid)/math.sqrt(24)
    kinematics=stage.normalized(after,stage.particle_norm,valid)[:,:,0]
    score=stage.particle.qkv[0](kinematics)[...,0].sum()
    derivative=torch.autograd.grad(score,h)[0]
    assert derivative[:,:,2].norm()>1e-9

def test_native_eval_prefix_and_public_binary_mask():
    m=build_model(trim=True).eval();v=values(7);v[3]=v[3].float();v[3][0,0,0]=.1
    with pytest.raises(ValueError,match='binary'):m(*v)
    v=values(7);v[3][0,0,1]=False
    with pytest.raises(ValueError,match='prefix'):m(*v)
    singleton=values(1,1)
    assert m.eval()(*singleton).isfinite().all()
    m.train()
    with pytest.raises(ValueError,match='two valid pairs'):m(*singleton)

def test_dense_query_reference_across_multiple_tiles_with_shared_dropout():
    m=build_model(trim=False,checkpointed=False).double().train();dense=deepcopy(m)
    for stage in dense.stages:stage.particle.query_chunk=128
    v=[t.double() if t.dtype!=torch.bool else t for t in values(65,1)]
    masks=dropout_masks(1,65)
    a=m.forward_core(*v,masks=masks);b=dense.forward_core(*v,masks=masks)
    torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-8)
    a.square().sum().backward();b.square().sum().backward()
    for (n,p),(_,q) in zip(m.named_parameters(),dense.named_parameters()):torch.testing.assert_close(p.grad,q.grad,atol=1e-9,rtol=1e-7,msg=n)

def test_every_supplied_input_family_has_active_gradient_and_extremes():
    m=build_model(trim=False).double().eval();v=values(7)
    v=[t.double().requires_grad_() if t.dtype!=torch.bool else t for t in v]
    out=m.forward_core(*v);out.square().sum().backward()
    for tensor in v[:3]:
        assert tensor.grad is not None and tensor.grad.isfinite().all()
        assert (tensor.grad.abs().sum((0,2))>1e-12).all()
    for scale in (0.,1e-6,1e6):
        x=values(3);x[1][:,:5]*=scale
        if scale==0.:x[2].zero_();x[2][:,3]=1
        assert m(*[t.double() if t.dtype!=torch.bool else t for t in x]).isfinite().all()
    x=values(3);x[2][:,0]=1e-6;x[2][:,1]=torch.tensor([1e-10,-1e-10,0]);x[2][:,2]=1e-6;x[2][:,3]=1
    assert m(*[t.double() if t.dtype!=torch.bool else t for t in x]).isfinite().all()
