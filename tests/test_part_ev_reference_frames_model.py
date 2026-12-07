from copy import deepcopy
import pytest
import torch
from part_ev_reference_frames.model import build_model,head_key,assert_clear
from part_ev_reference_frames.features import FrameStage,FrameBundle
from part_ev_reference_frames.geometry import prepare
from part_ev_reference_frames.oracle import dense_encode

torch.set_num_threads(2)

def inputs(n=7,b=2):
    torch.manual_seed(303);v=torch.randn(b,4,n);v[:,3]=v[:,:3].square().sum(1).sqrt()+1
    return [torch.zeros(b,2,n),torch.randn(b,17,n),v,torch.ones(b,1,n,dtype=torch.bool)]

def activate(model):
    with torch.no_grad():
        for block in model.mod.blocks:block.attn.attention.state.output.normal_(std=.02)
        for i in range(4,8):
            a=model.mod.blocks[i].attn.attention;a.frame_output.normal_(std=.02)
            a.frame_bias.weight.normal_(std=.08);a.frame_bias.bias.normal_(std=.1)

def test_initial_count_weights_rng_and_native_gradients():
    torch.manual_seed(101);control=build_model('control',trim=False);rng=torch.get_rng_state().clone()
    torch.manual_seed(101);candidate=build_model(trim=False);assert torch.equal(rng,torch.get_rng_state())
    assert sum(p.numel() for p in candidate.parameters())==2397640
    assert len([n for n,_ in candidate.named_parameters() if head_key(n)])==28
    for n,p in control.state_dict().items():assert torch.equal(p,candidate.state_dict()[n])
    xs=inputs();rows=[];grad=[]
    for m in (control,candidate):
        m.train();torch.manual_seed(772);y=m(*xs);y.square().mean().backward();rows.append(y.detach())
        grad.append({n:p.grad for n,p in m.named_parameters() if not head_key(n)})
    torch.testing.assert_close(*rows,rtol=1e-5,atol=1e-6)
    for n in grad[0]:torch.testing.assert_close(grad[0][n],grad[1][n],rtol=1e-4,atol=1e-5)
    assert_clear(candidate)

def test_all_active_gradients_and_two_forward_lifetimes():
    model=build_model(trim=False);activate(model)
    a=model(*inputs(7));b=model(*inputs(5));(a.square().mean()+b.square().mean()).backward()
    for n,p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),n
        if head_key(n):assert p.grad.abs().max()>0,n
    assert_clear(model)

@pytest.mark.parametrize('n',[3,67])
def test_checkpoint_chunk_vs_dense_values_and_gradients(n):
    fast=build_model(trim=False);activate(fast);slow=build_model(trim=False,checkpointed=False,chunk=128)
    slow.load_state_dict(fast.state_dict());xs=inputs(n,2);xs[3][1,0,1::2]=False;ys=[];grads=[]
    for model in (fast,slow):
        torch.manual_seed(919);out=model(*xs);out.square().mean().backward();ys.append(out.detach());grads.append({n:p.grad for n,p in model.named_parameters()})
    torch.testing.assert_close(*ys,rtol=1e-5,atol=1e-6)
    for key in grads[0]:torch.testing.assert_close(grads[0][key],grads[1][key],rtol=1e-4,atol=1e-5)

def test_double_stage_direct_loop_oracle_and_frame_exchange():
    torch.manual_seed(42);stage=FrameStage('after4',chunk=2).double();other=deepcopy(stage)
    xs=inputs(3,1);p=prepare(xs[2],xs[3][:,0]);H=torch.randn(1,3,128,dtype=torch.double,requires_grad=True)
    bank,bundle,healthy=stage(H,p);target=dense_encode(other,bundle)
    torch.testing.assert_close(bank,target,rtol=1e-9,atol=1e-10);assert healthy
    a=torch.autograd.grad(bank.square().sum(),(H,*stage.parameters()),retain_graph=True)
    # The dense reference uses this same graph-connected bundle for independent
    # pair encoding, so compare H and scorer gradients on the common source.
    ref=torch.autograd.grad(target.square().sum(),(H,*stage.parameters()),retain_graph=True,allow_unused=True)
    torch.testing.assert_close(a[0],ref[0],rtol=1e-7,atol=1e-9)
    swapped=FrameBundle(bundle.source,*(getattr(bundle,n).flip(1) for n in ('ell','z','direction','availability','h','c','globals')),
        bundle.valid,bundle.active,bundle.healthy)
    exchanged,_=stage.encode(swapped);torch.testing.assert_close(bank,exchanged,rtol=1e-9,atol=1e-10)

def test_permutation_and_inactive_native_identity():
    model=build_model(trim=False).eval();activate(model)
    xs=inputs(9);xs[3][1,0,1::2]=False;order=torch.randperm(9)
    with torch.no_grad():a=model(*xs);b=model(*(v[:,:,order] for v in xs))
    torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
    control=build_model('control',trim=False).eval();control.load_state_dict({n:p for n,p in model.state_dict().items() if not head_key(n)})
    for kind in ('singleton','zero','unsupported'):
        disabled=inputs(3)
        if kind=='singleton':disabled[3][:,:,1:]=False
        if kind=='zero':disabled[2].zero_()
        if kind=='unsupported':
            disabled[2].zero_();disabled[2][:,0]=1.;disabled[2][:,3]=.5
        with torch.no_grad():x=model(*disabled);y=control(*disabled)
        torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)


def test_physical_stage_bindings_fail_closed_and_native_inputs_are_untouched():
    model=build_model(trim=False);activate(model);xs=inputs(7)
    saved=[v.clone() for v in xs];model(*xs).square().mean().backward()
    for actual,expected in zip(xs,saved):assert torch.equal(actual,expected)
    p=prepare(xs[2],xs[3][:,0]);H=torch.randn(2,7,128)
    bank,bundle,_=model.mod.reference_frames['after6'](H,p)
    attention=model.mod.blocks[4].attn.attention
    with pytest.raises(ValueError):attention.bind_frame(bank,bundle)
    attention.bind(torch.zeros(2,64,7,7),p.valid)
    with pytest.raises(ValueError):attention.bind_frame(bank,bundle) # Wrong stage even when native mask exists.
    bank,bundle,_=model.mod.reference_frames['after4'](H,p)
    with pytest.raises(ValueError):attention.bind_frame(bank.half(),bundle)
    attention.bind_frame(bank,bundle)
    with pytest.raises(ValueError,match='Stale'):attention.bind_frame(bank,bundle)
    attention.clear();assert_clear(model)
