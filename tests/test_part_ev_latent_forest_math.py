"""Independent distributions, readout gradients and domain/masking regressions."""
import math
import pytest
import torch
from part_ev_latent_forest.inference import infer
from part_ev_latent_forest.oracle import enumerate_forests
from part_ev_latent_forest.potentials import graph

torch.set_num_threads(2)
D=torch.float64


def fixture(n,seed=731):
    g=torch.Generator().manual_seed(seed+n)
    logw=torch.randn(n*(n-1)//2,generator=g,dtype=D,requires_grad=True)
    logq=torch.randn(n,generator=g,dtype=D,requires_grad=True)
    v=torch.randn(n,32,generator=g,dtype=D).tanh().requires_grad_()
    f=torch.randn(n,16,generator=g,dtype=D).tanh().requires_grad_()
    return logw,logq,v,f


def weights(logw,n):
    ids=torch.triu_indices(n,n,1);w=logw.new_zeros(n,n).index_put(tuple(ids),logw.exp())
    return w+w.T


def evaluate(logw,logq,v,f,oracle=False):
    w=weights(logw,len(logq));q=logq.exp()
    if oracle:return enumerate_forests(w,q,v,f)
    row=infer(w[None],q[None],torch.ones(1,len(q),dtype=torch.bool),v[None],f[None])
    return {k:x[0] if isinstance(x,torch.Tensor) else x for k,x in row.items()}


@pytest.mark.parametrize('n',[1,2,3,4,5])
def test_every_distribution_statistic_and_readout_matches_enumeration(n):
    args=fixture(n);actual=evaluate(*args);expected=evaluate(*args,oracle=True)
    for key in ('log_partition','p','e','u','joint','m','variance','distinct','entropy','moment','nodes','root_message','local_message'):
        torch.testing.assert_close(actual[key],expected[key],rtol=1e-8,atol=1e-10,msg=key)
    torch.testing.assert_close(actual['joint'].sum(),actual['distinct'],rtol=1e-8,atol=1e-10)
    assert expected['states']==(n+1)**(n-1)
    if n==1:
        assert actual['entropy']==actual['variance']==actual['distinct']==0
        torch.testing.assert_close(actual['local_message'],args[2]/2)


def test_two_node_independent_closed_form():
    w=torch.tensor([[[0.,.7],[.7,0.]]],dtype=D);q=torch.tensor([[.4,1.3]],dtype=D)
    v=torch.ones(1,2,32,dtype=D);f=torch.ones(1,2,16,dtype=D)
    r=infer(w,q,torch.ones(1,2,dtype=torch.bool),v,f);z=.4*1.3+.7*(.4+1.3);edge=.7*(.4+1.3)/z
    assert float(r['log_partition'].exp())==pytest.approx(z)
    assert float(r['p'][0,0])==pytest.approx(.4*(1.3+.7)/z)
    assert float(r['u'][0,0,1])==pytest.approx(.7*1.3/z)
    assert float(r['joint'][0,0,1])==pytest.approx(.4*1.3/z)
    assert float(r['variance'])==pytest.approx(edge*(1-edge))


@pytest.mark.parametrize('seed',[8,31])
def test_readout_derived_gradients_match_independent_enumeration(seed):
    args=fixture(4,seed);fast=evaluate(*args);slow=evaluate(*args,oracle=True)
    loss=lambda r:r['moment'].square().sum()+.17*r['entropy']+.13*r['variance']+.19*r['nodes'].sin().sum()+.07*r['distinct']
    ga=torch.autograd.grad(loss(fast),args,retain_graph=True);gb=torch.autograd.grad(loss(slow),args,retain_graph=True)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-9)
    edge,root=torch.autograd.grad(fast['log_partition'],args[:2],create_graph=True)
    ids=torch.triu_indices(4,4,1)
    torch.testing.assert_close(edge,fast['e'][tuple(ids)],rtol=1e-7,atol=1e-9)
    torch.testing.assert_close(root,fast['p'],rtol=1e-7,atol=1e-9)
    hessian=torch.stack([torch.autograd.grad(x,args[1],retain_graph=True)[0] for x in root])
    expected=-fast['k'].square()+torch.diag(fast['p'])
    torch.testing.assert_close(hessian,expected,rtol=1e-7,atol=1e-9)


def test_gradcheck_and_three_directional_scales_at_repeated_eigenvalues():
    n=3;args=(torch.zeros(3,dtype=D,requires_grad=True),torch.zeros(n,dtype=D,requires_grad=True),*fixture(n)[2:])
    def fun(*x):
        r=evaluate(*x);return torch.cat((r['nodes'].flatten(),r['moment'].flatten(),torch.stack((r['entropy'],r['variance']))))
    assert torch.autograd.gradcheck(fun,args,eps=1e-6,rtol=1e-3,atol=1e-5,fast_mode=True)
    directions=[torch.linspace(-.2,.4,x.numel(),dtype=D).reshape_as(x) for x in args]
    loss=fun(*args).square().sum();grads=torch.autograd.grad(loss,args);vjp=sum((g*d).sum() for g,d in zip(grads,directions))
    for eps in (1e-4,1e-5,1e-6):
        a=fun(*[x+eps*d for x,d in zip(args,directions)]).square().sum()
        b=fun(*[x-eps*d for x,d in zip(args,directions)]).square().sum()
        torch.testing.assert_close((a-b)/(2*eps),vjp,rtol=1e-3,atol=1e-5)


@pytest.mark.parametrize('scale',[1e-80,1.,1e80])
def test_common_scale_gauge_and_separate_scaling_effects(scale):
    args=fixture(3);w=weights(args[0],3)[None];q=args[1].exp()[None];valid=torch.ones(1,3,dtype=torch.bool)
    a=infer(w,q,valid,args[2][None],args[3][None]);b=infer(w*scale,q*scale,valid,args[2][None],args[3][None])
    for key in ('p','e','u','joint','m','variance','entropy','moment','nodes'):
        torch.testing.assert_close(a[key],b[key],rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(b['log_partition']-a['log_partition'],torch.full((1,),3*math.log(scale),dtype=D))
    high=infer(w*10,q,valid,args[2][None],args[3][None]);root=infer(w,q*10,valid,args[2][None],args[3][None])
    assert high['m']<a['m']<root['m']


def test_zero_edges_disconnected_graphs_and_root_assignment_meaning():
    w=torch.zeros(1,4,4,dtype=D);q=torch.tensor([[.7,1.,2.,1.3]],dtype=D);v=torch.randn(1,4,32,dtype=D).tanh();f=torch.randn(1,4,16,dtype=D).tanh()
    valid=torch.ones(1,4,dtype=torch.bool)
    r=infer(w,q,valid,v,f,components=4)
    assert r['m']==4 and r['variance']==0 and abs(float(r['entropy']))<1e-10
    torch.testing.assert_close(r['u'],torch.eye(4,dtype=D)[None])
    w[0,0,1]=w[0,1,0]=.9
    r=infer(w,q,valid,v,f,components=3);o=enumerate_forests(w[0],q[0],v[0],f[0])
    for key in ('p','e','u','joint','m','variance','entropy'):torch.testing.assert_close(r[key][0],o[key])
    assert not torch.allclose(o['u'],o['u'].T)
    assert not torch.allclose(o['joint'],o['different_component'])
    complete=evaluate(*fixture(3),oracle=True)
    assert bool((complete['e'][torch.triu(torch.ones(3,3,dtype=torch.bool),1)]>0).all())


def test_mask_holes_poison_and_zero_invalid_gradients():
    args=fixture(3);w=weights(args[0],3);q=args[1].exp();valid=torch.tensor([[True,False,True,False,True]])
    pos=torch.tensor([0,2,4]);ww=torch.full((1,5,5),float('nan'),dtype=D);qq=torch.full((1,5),float('nan'),dtype=D)
    vv=torch.full((1,5,32),float('nan'),dtype=D);ff=torch.full((1,5,16),float('nan'),dtype=D)
    ww[0,pos[:,None],pos[None,:]]=w;qq[0,pos]=q;vv[0,pos]=args[2];ff[0,pos]=args[3]
    ww=ww.detach().requires_grad_();qq=qq.detach().requires_grad_();vv=vv.detach().requires_grad_();ff=ff.detach().requires_grad_()
    r=infer(ww,qq,valid,vv,ff);base=evaluate(*args)
    torch.testing.assert_close(r['p'][0,pos],base['p']);torch.testing.assert_close(r['moment'][0],base['moment'])
    loss=r['nodes'].sum()+r['moment'].sum()+r['entropy'].sum()
    derivatives=torch.autograd.grad(loss,(ww,qq,vv,ff))
    for grad,mask in zip(derivatives,(valid[:,:,None]&valid[:,None,:],valid,valid[...,None].expand_as(vv),valid[...,None].expand_as(ff))):
        assert (grad[~mask]==0).all() and grad.isfinite().all()


@pytest.mark.parametrize('n',[1,2,3,7,17,63,64,65,97,128])
def test_learned_graph_bounds_permutations_and_extreme_preferences(n):
    g=torch.Generator().manual_seed(n);a=torch.randn(2,n,16,generator=g,dtype=D,requires_grad=True)
    features=torch.randn(2,n,4,generator=g,dtype=D);features[...,2:]=features[...,2:].tanh()
    roots=torch.linspace(-50,50,n,dtype=D)[None].expand(2,-1).clone().requires_grad_()
    alpha=torch.tensor([-100.,100.],dtype=D,requires_grad=True);theta=torch.tensor([-100.,0.,100.],dtype=D,requires_grad=True)
    valid=torch.ones(2,n,dtype=torch.bool);v=torch.randn(2,n,32,generator=g,dtype=D).tanh();f=torch.randn(2,n,16,generator=g,dtype=D).tanh()
    w,q,scale=graph(a,roots,alpha,theta,features,valid);r=infer(w,q,valid,v,f,primary=True,alpha=scale)
    assert ((scale>=.125)&(scale<=256)).all() and (q.mean(-1)-1).abs().max()<1e-12
    perm=torch.arange(n-1,-1,-1);wp,qp,ap=graph(a[:,perm],roots[:,perm],alpha,theta,features[:,perm],valid)
    p=infer(wp,qp,valid,v[:,perm],f[:,perm],primary=True,alpha=ap)
    torch.testing.assert_close(r['moment'],p['moment'],rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(r['scalars'],p['scalars'],rtol=1e-8,atol=1e-10)
    if n>1:
        torch.autograd.grad(r['moment'].sum()+r['entropy'].sum()+r['nodes'].sum(),(a,roots,alpha,theta))


@pytest.mark.parametrize('bad',['negative','nan','bad_q','asymmetric','diagonal','empty'])
def test_invalid_primitive_never_returns_healthy_evidence(bad):
    w=torch.ones(1,3,3,dtype=D)-torch.eye(3,dtype=D)[None];q=torch.ones(1,3,dtype=D);valid=torch.ones(1,3,dtype=torch.bool)
    if bad=='negative':w[0,0,1]=w[0,1,0]=-1
    elif bad=='nan':w[0,0,1]=float('nan')
    elif bad=='bad_q':q[0,0]=0
    elif bad=='asymmetric':w[0,0,1]=2
    elif bad=='diagonal':w[0,0,0]=1
    else:valid[:]=False
    with pytest.raises((ValueError,FloatingPointError)):
        infer(w,q,valid,torch.zeros(1,3,32,dtype=D),torch.zeros(1,3,16,dtype=D))

def test_distinct_root_feature_matrix_can_be_indefinite_and_upper_triangle_is_isometric():
    w=torch.ones(1,3,3,dtype=D)-torch.eye(3,dtype=D)[None];q=torch.ones(1,3,dtype=D)
    f=torch.zeros(1,3,16,dtype=D);f[0,:,:3]=torch.eye(3,dtype=D)
    row=infer(w,q,torch.ones(1,3,dtype=torch.bool),torch.zeros(1,3,32,dtype=D),f)
    assert torch.linalg.eigvalsh(row['moment']).min()<0
    torch.testing.assert_close(row['upper'].square().sum(),row['moment'].square().sum(),rtol=1e-12,atol=1e-12)
    assert row['variance']<((row['p']*(1-row['p'])).sum(-1))

def test_nonfinite_valid_raw_root_scores_cannot_hide_behind_sigmoid():
    valid=torch.ones(1,3,dtype=torch.bool)
    for value in (float('inf'),float('-inf'),float('nan')):
        with pytest.raises(FloatingPointError):
            graph(torch.zeros(1,3,16,dtype=D),torch.full((1,3),value,dtype=D),
                  torch.zeros(1,dtype=D),torch.zeros(3,dtype=D),torch.zeros(1,3,4,dtype=D),valid)
