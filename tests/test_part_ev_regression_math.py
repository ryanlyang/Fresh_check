"""Independent row-deletion solves, not a second copy of PRESS algebra."""
import copy
import math
import pytest
import torch
from part_ev_regression.regression import RegressionStage, fit_projected

torch.set_num_threads(2)

def explicit(keys,values,scores,mask,lam,*,renormalize=False):
    batch,length,key_width=keys.shape;predictions=[];thetas=[];leverages=[]
    for b in range(batch):
        ids=mask[b].nonzero().flatten();count=len(ids)
        x=torch.cat((torch.ones(length,1,dtype=keys.dtype),keys[b]),-1)
        w=(1+.5*scores[b].tanh())/count
        gram=sum((w[j]*torch.outer(x[j],x[j]) for j in ids),torch.zeros(key_width+1,key_width+1,dtype=keys.dtype))
        cross=sum((w[j]*torch.outer(x[j],values[b,j]) for j in ids),torch.zeros(key_width+1,values.shape[-1],dtype=keys.dtype))
        a=gram+lam*torch.eye(key_width+1,dtype=keys.dtype)
        thetas.append(torch.linalg.solve(a,cross))
        rows=[];hs=[]
        for i in range(length):
            if not mask[b,i]:
                rows.append(values[b,i]*0);hs.append(scores[b,i]*0);continue
            others=ids[ids!=i]
            local_w=w*(count/max(1,count-1)) if renormalize else w
            aa=lam*torch.eye(key_width+1,dtype=keys.dtype)
            cc=torch.zeros(key_width+1,values.shape[-1],dtype=keys.dtype)
            for j in others:
                aa=aa+local_w[j]*torch.outer(x[j],x[j])
                cc=cc+local_w[j]*torch.outer(x[j],values[b,j])
            rows.append(x[i]@torch.linalg.solve(aa,cc))
            hs.append(w[i]*(x[i]@torch.linalg.solve(a,x[i])))
        predictions.append(torch.stack(rows));leverages.append(torch.stack(hs))
    return torch.stack(predictions),torch.stack(thetas),torch.stack(leverages)

@pytest.mark.parametrize('n',[1,2,3,7,17])
@pytest.mark.parametrize('ridge',[.05,.1,.5])
@pytest.mark.parametrize('kind',['random','identical','collinear','zero'])
def test_deleted_fit_matches_independent_refits(n,ridge,kind):
    torch.manual_seed(9)
    keys=torch.randn(2,n,16,dtype=torch.float64).tanh()/4
    values=torch.nn.functional.layer_norm(torch.randn(2,n,32,dtype=torch.float64),(32,))
    if kind=='identical':keys=keys[:,:1].expand_as(keys).clone()
    if kind=='collinear':keys=keys[:,:1].expand_as(keys).clone()+1e-8*torch.randn_like(keys)
    if kind=='zero':values.zero_()
    scores=torch.randn(2,n,dtype=torch.float64)*10
    mask=torch.ones(2,n,dtype=torch.bool)
    if n>=3:mask[1,1::2]=False
    result=fit_projected(keys,values,scores,mask,torch.tensor(ridge,dtype=torch.float64))
    expected,theta,h=explicit(keys,values,scores,mask,ridge)
    torch.testing.assert_close(result['prediction'],expected,rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(result['theta'],theta,rtol=1e-8,atol=1e-10)
    torch.testing.assert_close(result['leverage'],h,rtol=1e-8,atol=1e-10)
    assert bool(result['flags'].all())
    eig=torch.linalg.eigvalsh(result['gram'])
    assert bool((eig[:,-1]/eig[:,0]<=61+1e-9).all())

def test_deletion_keeps_original_count_and_excludes_only_direct_target():
    torch.manual_seed(17)
    k=(torch.randn(1,3,2,dtype=torch.float64).tanh()/4).requires_grad_()
    y=torch.randn(1,3,4,dtype=torch.float64,requires_grad=True)
    s=torch.randn(1,3,dtype=torch.float64,requires_grad=True)
    m=torch.ones(1,3,dtype=torch.bool);lam=torch.tensor(.1,dtype=torch.float64,requires_grad=True)
    p=fit_projected(k,y,s,m,lam)['prediction']
    wrong=explicit(k,y,s,m,lam,renormalize=True)[0]
    assert not torch.allclose(p,wrong)
    grad=torch.autograd.grad(p[0,0].sum(),y,retain_graph=True)[0]
    assert float(grad[0,0].abs().max())<1e-10
    assert bool(grad[0,1:].abs().sum()>0)
    reference=explicit(k,y,s,m,lam)[0]
    probe=torch.randn_like(p)
    a=torch.autograd.grad((p*probe).sum(),(k,y,s,lam),retain_graph=True)
    b=torch.autograd.grad((reference*probe).sum(),(k,y,s,lam))
    for actual,expected in zip(a,b):torch.testing.assert_close(actual,expected,rtol=1e-7,atol=1e-9)

def test_gradcheck_projected_fit_and_ridge():
    torch.manual_seed(8)
    k=(torch.randn(1,3,2,dtype=torch.float64)/5).requires_grad_()
    y=torch.randn(1,3,4,dtype=torch.float64,requires_grad=True)
    s=torch.randn(1,3,dtype=torch.float64,requires_grad=True)
    l=torch.tensor(.13,dtype=torch.float64,requires_grad=True)
    m=torch.tensor([[True,False,True]])
    assert torch.autograd.gradcheck(lambda a,b,c,d:fit_projected(a,b,c,m,d)['prediction'],
                                   (k,y,s,l),fast_mode=True)

def test_stage_identity_inventory_masked_backward_and_small_jets():
    stage=RegressionStage(checkpointed=False).double()
    assert sum(p.numel() for p in stage.parameters())==49074
    assert len(list(stage.parameters()))==14
    assert next(iter(dict(stage.named_parameters())))=='rho'
    assert math.isclose(float(.05+.45*stage.rho.sigmoid()),.1,rel_tol=1e-7)
    h=torch.randn(5,2,128,dtype=torch.float64,requires_grad=True)
    m=torch.tensor([[1,0,0,0,0],[1,0,1,1,0]],dtype=torch.bool)
    original=h.detach().clone()
    out,flags=stage(h,m)
    assert bool(flags.all());assert torch.equal(out,h)
    with torch.no_grad():stage.output.weight.normal_(std=.03)
    fitted=stage.details(h,m)
    assert torch.equal(fitted['delta'][0],torch.zeros_like(fitted['delta'][0]))
    assert torch.equal(fitted['delta'][~m],torch.zeros_like(fitted['delta'][~m]))
    (fitted['updated'].transpose(0,1)[m].square().sum()).backward()
    assert bool(torch.isfinite(h.grad).all())
    assert torch.equal(h.grad.transpose(0,1)[~m],torch.zeros_like(h.grad.transpose(0,1)[~m]))
    assert torch.equal(h.detach(),original)

def test_garbage_padding_cannot_create_sqrt_nan_gradients():
    stage=RegressionStage(checkpointed=False).double()
    with torch.no_grad():stage.output.weight.normal_(std=.02)
    mask=torch.tensor([[1,0,1],[0,1,0]],dtype=torch.bool)
    h=torch.randn(3,2,128,dtype=torch.float64)
    h.transpose(0,1)[~mask]=float('nan');h.requires_grad_()
    details=stage.details(h,mask)
    assert bool(details['health'].all())
    details['updated'].transpose(0,1)[mask].square().sum().backward()
    assert all(p.grad is None or bool(p.grad.isfinite().all()) for p in stage.parameters())
    assert bool(h.grad.isfinite().all())


def test_observations_are_bounded_summaries_not_per_jet_arrays():
    from part_ev_regression.observations import collect,record
    from part_ev_regression.regression import HEALTH_NAMES,STAT_NAMES
    import json
    with collect() as row:
        record('after4',torch.ones(512,len(HEALTH_NAMES),dtype=torch.bool),torch.ones(512,len(STAT_NAMES)))
    assert row['after4']['jets']==512
    assert set(row['after4']['statistics'])==set(STAT_NAMES)
    assert len(json.dumps(row))<2500

@pytest.mark.parametrize('n',[1,2,16,17,65,97,128])
def test_permutation_padding_batch_independence_and_checkpoint(n):
    torch.manual_seed(19);a=RegressionStage(checkpointed=False)
    with torch.no_grad():a.output.weight.normal_(std=.01)
    b=copy.deepcopy(a);b.checkpointed=True
    h=torch.randn(n,2,128,requires_grad=True);m=torch.ones(2,n,dtype=torch.bool)
    if n>2:m[1,1::2]=False
    ah=h.detach().clone().requires_grad_();bh=h.detach().clone().requires_grad_()
    x,xf=a(ah,m);y,yf=b(bh,m)
    torch.testing.assert_close(x,y,rtol=2e-4,atol=2e-5)
    x.square().mean().backward();y.square().mean().backward()
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,rtol=1e-3,atol=2e-4)
    order=torch.randperm(n)
    perm,_=a(h[order],m[:,order])
    torch.testing.assert_close(perm,x[order],rtol=2e-4,atol=2e-5)
    single,_=a(h[:,:1],m[:1])
    torch.testing.assert_close(single,x[:,:1],rtol=2e-4,atol=2e-5)
    if n<128:
        padded=torch.cat((h,torch.randn(1,2,128)),0)
        result,_=a(padded,torch.cat((m,torch.zeros(2,1,dtype=torch.bool)),1))
        torch.testing.assert_close(result[:n],x,rtol=2e-4,atol=2e-5)
