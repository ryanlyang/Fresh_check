"""Dense finite-program/VJP and finite-difference witnesses, independently reconstructed."""
import torch
from .transport import action
from . import oracle as O,packets as Q

CASES=[(n,seed) for n in (1,2,3,7,17,65,97,128) for seed in (817,2519)]

def inputs(n,seed):
    g=torch.Generator().manual_seed(seed+n)
    q=torch.randn(2,2,n,8,generator=g,dtype=torch.float64)
    k=torch.randn(2,2,n,8,generator=g,dtype=torch.float64)
    v=torch.randn(2,2,n,16,generator=g,dtype=torch.float64)
    valid=torch.ones(2,n,dtype=torch.bool)
    if n>1:valid[1,1::3]=False
    theta=torch.tensor([-.6931471805599453,.271],dtype=torch.float64)
    return (q,k,v,theta),valid

def objective(y):return (y*torch.linspace(.1,1.1,y.numel(),dtype=y.dtype).reshape_as(y)).sum()

def directional():
    raw,valid=inputs(3,901);xs=tuple(x.clone().requires_grad_() for x in raw)
    y=action(*xs[:3],valid,xs[3]);gs=torch.autograd.grad(objective(y),xs)
    g=torch.Generator().manual_seed(970);ds=tuple(torch.randn(x.shape,generator=g,dtype=x.dtype) for x in xs)
    norm=sum(float(d.square().sum()) for d in ds)**.5;ds=tuple(d/norm for d in ds)
    analytic=sum(float((a*d).sum()) for a,d in zip(gs,ds));rows=[]
    for h in (1e-4,1e-5,1e-6):
        plus=[x.detach()+h*d for x,d in zip(xs,ds)];minus=[x.detach()-h*d for x,d in zip(xs,ds)]
        yp,_=O.transport(*plus[:3],valid,plus[3]);ym,_=O.transport(*minus[:3],valid,minus[3])
        value=float((objective(yp)-objective(ym))/(2*h))
        if abs(value-analytic)>1e-9+1e-7*abs(analytic):raise ValueError('Independent dense central difference failed')
        rows.append(dict(h=h,actual=analytic,reference=value))
    # Small nondegenerate primitive, all q/k/v/theta derivatives through solve.
    q,k,v,theta=(x[:1,:1].clone().requires_grad_() if i<3 else x[:1].clone().requires_grad_() for i,x in enumerate(raw))
    vv=valid[:1]
    passed=torch.autograd.gradcheck(lambda q,k,v,t:action(q,k,v,vv,t),(q,k,v,theta),eps=1e-6,rtol=1e-3,atol=1e-5)
    return dict(gradcheck=bool(passed),directions=ds,records=rows)

def checks(*,packet_root=None):
    records=[]
    for n,seed in CASES:
        raw,valid=inputs(n,seed);xs=tuple(x.clone().requires_grad_() for x in raw)
        actual,details=action(*xs[:3],valid,xs[3],details=True);ref,info=O.transport(*xs[:3],valid,xs[3])
        value=Q.close(actual,ref,rtol=1e-8,atol=1e-10)
        ga=torch.autograd.grad(objective(actual),xs);gr=torch.autograd.grad(objective(ref),xs)
        for a,b in zip(ga,gr):Q.close(a,b,rtol=1e-7,atol=1e-9)
        records.append(dict(n=n,seed=seed,inputs=raw,valid=valid,actual=actual.detach(),reference=ref.detach(),
            actual_gradients=ga,reference_gradients=gr,value=value))
    fd=directional();result=dict(passed=True,cases=len(records),gradcheck=fd['gradcheck'],directional=fd['records'])
    if packet_root is not None:result['packet']=Q.save(packet_root,'probes/math/core_dense.pt',dict(records=records,directional=fd),limit=32*2**20)
    return result

def reconstruct(row,root):
    from .restart import compare
    raw=Q.load(root,row['packet'])
    if row['cases']!=len(CASES) or len(raw['records'])!=len(CASES) or row['gradcheck'] is not True:raise ValueError('Complete dense core case population')
    for record,(n,seed) in zip(raw['records'],CASES):
        xs,valid=inputs(n,seed);compare(record['inputs'],xs,exact=True);compare(record['valid'],valid,exact=True)
        if (record['n'],record['seed'])!=(n,seed):raise ValueError('Core fixture identity')
        xs=tuple(x.requires_grad_() for x in xs);y,_=O.transport(*xs[:3],valid,xs[3]);gr=torch.autograd.grad(objective(y),xs)
        for key in ('actual','reference'):Q.close(record[key],y,rtol=1e-8,atol=1e-10)
        for key in ('actual_gradients','reference_gradients'):
            for a,b in zip(record[key],gr):Q.close(a,b,rtol=1e-7,atol=1e-9)
    expected=directional()
    compare(raw['directional'],expected,exact=True)
    if row['directional']!=expected['records']:raise ValueError('Reconstructed finite differences differ')
