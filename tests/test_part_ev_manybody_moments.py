import copy
import pytest
import torch
from part_ev_manybody.moments import distinct_moments,normalize_positive,order_views
from part_ev_manybody.oracle import enumerate_moments,oracle_head
from part_ev_manybody.messages import ManyBodyHead

torch.set_num_threads(2)

def fixture(n,kind='random',dtype=torch.float64):
    torch.manual_seed(71+n)
    roles=[torch.randn(2,2,n,3,dtype=dtype).tanh() for _ in range(3)]
    mask=torch.ones(2,2,n,dtype=torch.bool)
    mask[1,0,1::2]=False;mask[1,1]=False
    if kind=='constant':roles=[torch.ones_like(v)*.8 for v in roles]
    if kind=='zero':roles=[torch.zeros_like(v) for v in roles]
    if kind=='tiny':roles=[v*1e-4 for v in roles]
    raw=1+.5*torch.randn(2,2,2,n,dtype=dtype).tanh()
    return roles,normalize_positive(raw,mask),mask

@pytest.mark.parametrize('n',[1,2,3,4,6])
@pytest.mark.parametrize('kind',['random','constant','zero','tiny'])
def test_all_moments_against_independent_ordered_enumeration(n,kind):
    roles,pi,mask=fixture(n,kind)
    got=distinct_moments(*roles,pi,mask);expected=enumerate_moments(*roles,pi,mask)
    for key in expected:
        if isinstance(expected[key],list):
            for left,right in zip(got[key],expected[key]):torch.testing.assert_close(left,right,rtol=1e-9,atol=1e-10)
        else:torch.testing.assert_close(got[key],expected[key],rtol=1e-9,atol=1e-10)
    assert bool(got['flags'].all())


def test_two_sender_sign_and_three_sender_factorial_convention():
    a=torch.tensor([[[[1.],[-1.]]]],dtype=torch.float64);mask=torch.ones(1,1,2,dtype=torch.bool)
    pi=torch.full((1,1,1,2),.5,dtype=torch.float64)
    for b,expected in ((a,-1.),(-a,1.)):
        fit=distinct_moments(a,b,a,pi,mask)
        assert fit['means'][1][0,0,0,0]==expected
        assert fit['means'][2].eq(0).all()
    ones=torch.ones(1,1,3,1,dtype=torch.float64)
    fit=distinct_moments(ones,ones,ones,torch.full((1,1,1,3),1/3,dtype=torch.float64),torch.ones(1,1,3,dtype=torch.bool))
    torch.testing.assert_close(fit['masses'][2],torch.tensor([[[6/27]]],dtype=torch.float64))
    torch.testing.assert_close(fit['means'][2],torch.ones_like(fit['means'][2]))


def test_gradcheck_and_independent_mixed_role_score_gradients():
    roles,_,mask=fixture(4);roles=[v.requires_grad_() for v in roles]
    score=torch.randn(2,2,2,4,dtype=torch.float64,requires_grad=True)
    def calculate(*args):
        *abc,s=args;pi=normalize_positive(1+.5*s.tanh(),mask)
        fit=distinct_moments(*abc,pi,mask)
        return torch.cat([torch.cat(order_views(v,r,family_count=f,block='fixture'),-1)
            for v,r,f in zip(fit['means'],fit['rho'],(3,3,1))],-1)
    assert torch.autograd.gradcheck(calculate,(*roles,score),fast_mode=True,atol=1e-6,rtol=1e-4)
    pi=normalize_positive(1+.5*score.tanh(),mask)
    left=distinct_moments(*roles,pi,mask);right=enumerate_moments(*roles,pi,mask)
    for q in range(3):
        cotangent=torch.randn_like(left['means'][q])
        transform=lambda f:sum((x*cotangent).sum() for x in order_views(f['means'][q],f['rho'][q],family_count=(3,3,1)[q],block='fixture'))
        lg=torch.autograd.grad(transform(left),(*roles,score),retain_graph=True)
        rg=torch.autograd.grad(transform(right),(*roles,score),retain_graph=True)
        for a,b in zip(lg,rg):torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)


def test_unsupported_rows_are_exact_zero_with_zero_gradients_and_scale_invariance():
    roles,_,mask=fixture(2);roles=[v.requires_grad_() for v in roles]
    raw=torch.rand(2,2,2,2,dtype=torch.float64,requires_grad=True)+1
    pi=normalize_positive(raw,mask)
    torch.testing.assert_close(pi,normalize_positive(raw*7,mask),rtol=1e-14,atol=1e-15)
    fit=distinct_moments(*roles,pi,mask)
    grads=torch.autograd.grad(fit['means'][2].sum()+fit['rho'][2].sum(),(*roles,raw))
    assert all(g.eq(0).all() for g in grads)


def test_bad_formula_is_detected_and_negative_conditional_values_are_not_clamped():
    roles,pi,mask=fixture(4);fit=distinct_moments(*roles,pi,mask)
    wrong=fit['mu'][0]*fit['mu'][1]-torch.einsum('bhij,bijr->bhir',pi,roles[0]*roles[1])
    assert not torch.allclose(wrong,fit['numerators'][1][...,:3])
    no_last=fit['numerators'][2]-2*fit['tabc']
    assert not torch.allclose(no_last,fit['numerators'][2])


def test_actual_head_oracle_masking_and_all_fourteen_tensor_gradients():
    torch.manual_seed(17);head=ManyBodyHead().double()
    with torch.no_grad():
        for v in (head.readout2,head.readout3,head.readout4):v.normal_(std=.02)
        head.score.weight.normal_(std=.05);head.score.bias.normal_(std=.02)
    clone=copy.deepcopy(head)
    x=torch.randn(1,2,5,32,dtype=torch.float64,requires_grad=True);mask=torch.ones(1,2,5,dtype=torch.bool)
    mask[:,0,0]=False;mask[:,1,1]=False
    y=x.detach().clone().requires_grad_()
    out,flags=head(x,mask);reference,_=oracle_head(clone,y,mask)
    torch.testing.assert_close(out,reference,rtol=1e-9,atol=1e-10)
    cotangent=torch.randn_like(out);(out*cotangent).sum().backward();(reference*cotangent).sum().backward()
    torch.testing.assert_close(x.grad,y.grad,rtol=1e-7,atol=1e-9)
    assert x.grad[~mask].eq(0).all() and bool(flags.all())
    for p,q in zip(head.parameters(),clone.parameters()):
        assert p.grad is not None and bool(p.grad.abs().max()>0)
        torch.testing.assert_close(p.grad,q.grad,rtol=1e-7,atol=1e-9)
    junk=x.detach().clone();junk[~mask]=float('nan')
    masked,_=head(junk,mask);torch.testing.assert_close(masked,out)
    junk[mask]=float('inf');_,bad=head(junk,mask);assert not bool(bad.all())


def test_full_head_permutation_head_permutation_and_batch_isolation():
    torch.manual_seed(88);head=ManyBodyHead()
    with torch.no_grad():
        for p in (head.readout2,head.readout3,head.readout4):p.normal_(std=.02)
    x=torch.randn(2,3,6,32);m=torch.rand(2,3,6)>.2
    original,_=head(x,m);order=torch.randperm(6)
    permuted,_=head(x[:,:,order],m[:,:,order]);single,_=head(x[:1],m[:1])
    torch.testing.assert_close(original,permuted,rtol=3e-4,atol=1e-4)
    torch.testing.assert_close(original[:1],single,rtol=3e-4,atol=1e-4)


def test_actual_full_sender_capacity_does_not_construct_tuple_or_head_factor_banks():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    seen=[]
    class Sizes(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**(kwargs or {}))
            for value in tree_flatten(result)[0]:
                if isinstance(value,torch.Tensor):seen.append(value.numel())
            return result
    head=ManyBodyHead();x=torch.randn(2,16,128,32,requires_grad=True);mask=torch.ones(2,16,128,dtype=torch.bool)
    with torch.no_grad():
        for p in (head.readout2,head.readout3,head.readout4):p.normal_(std=.01)
    with Sizes():
        out,flags=head(x,mask)
        out.square().mean().backward()
    assert out.shape==(2,8,16,16) and bool(flags.all())
    assert max(seen)<=2*16*128*96
