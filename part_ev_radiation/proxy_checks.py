"""Small bounded CPU/CUDA layout/boundary proof, not a captured ROOT reproducer."""
import torch
from . import geometry as G
from . import proxy_evidence as E
from .oracle import coord


def layout(value,name):
    if name=='channel_major':return value.transpose(1,2).contiguous().transpose(1,2)
    if name=='strided':
        storage=value.new_zeros(*value.shape[:-1],8)
        storage[...,::2]=value
        return storage[...,::2]
    return value.contiguous()


def check(device):
    cases=[];worst=0.
    # No RNG changes: also safe as an early per-rank benchmark preflight.
    for batch,n in E.SHAPES:
        t=torch.arange(1,3*batch*n+1,device=device,dtype=torch.float64).reshape(batch,n,3)
        xyz=(t.sin()+torch.tensor([1.2,.3,.7],device=device))*torch.logspace(-7,5,n,device=device,dtype=torch.float64)[None,:,None]
        radius=torch.linalg.vector_norm(xyz,dim=-1)
        for name in E.LAYOUTS:
            for kind in E.KINDS:
                for composite in (False,True):
                    energy=radius*({'lightlike':1.,'lifted':1.-5e-13,'timelike':1.3,'masked_zero_pt':1.3}[kind])
                    p=layout(torch.cat((xyz,energy[...,None]),-1),name).detach().requires_grad_()
                    valid=torch.ones(batch,n,device=device,dtype=torch.bool)
                    if kind=='masked_zero_pt':
                        with torch.no_grad():p[...,0,:]=0
                        if n>1:
                            valid[...,1::2]=False
                            with torch.no_grad():p[...,1::2,:]=float('nan')
                    r=G.coordinates(p,valid,composite=composite)
                    # Independent componentwise arithmetic, with an explicit
                    # 64-epsilon * scale^2 roundoff bound near the null boundary.
                    q=torch.where(valid[...,None],p.detach(),torch.zeros_like(p))
                    norm=(q[...,0].square()+q[...,1].square()+q[...,2].square()).sqrt()
                    e=torch.maximum(q[...,3],norm);reference=(e-norm)*(e+norm)
                    units=(r['mass2']-torch.where(r['usable'],reference,torch.zeros_like(reference))).abs()
                    units=units/(torch.finfo(torch.float64).eps*torch.maximum(e.square(),torch.ones_like(e)))
                    worst=max(worst,float(units.detach().max()))
                    if worst>64:raise ValueError('Proxy independent mass roundoff bound')
                    for value in r.values():
                        if not bool(torch.isfinite(value).all()):raise ValueError('Nonfinite proxy layout proof')
                    loss=r['p'].square().sum()/1e12+r['mass2'].sum()/1e12+r['y'].sum()+r['phi'].sum()
                    gradient=torch.autograd.grad(loss,p)[0]
                    if not bool(gradient.isfinite().all()) or bool((r['mass2']<0).any()):
                        raise ValueError('Invalid proxy derivative/mass')
                    cases.append(dict(batch=batch,n=n,layout=name,kind=kind,composite=composite,
                                      finite_gradient=True,nonnegative_mass=True))
    # Smooth timelike points: independent scalar oracle for values AND gradients.
    p=torch.tensor([[[.7,.2,.4,1.8],[.3,-.5,.1,1.4]]],device=device,dtype=torch.float64,requires_grad=True)
    r=G.coordinates(p,torch.ones(1,2,device=device,dtype=torch.bool))
    oracle=[coord(row) for row in p[0]]
    actual=r['y'].sum()+r['phi'].sum()+r['mass2'].sum()+r['p'].sum()+r['pt'].sum()
    expected=sum(sum(x.sum() for x in row) for row in oracle)
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
    a=torch.autograd.grad(actual,p)[0];b=torch.autograd.grad(expected,p)[0]
    ratio=float(((a-b).abs()/(1e-10+1e-9*b.abs())).max())
    if ratio>1:raise ValueError('Proxy independent gradient oracle')
    for composite in (False,True):
        for bad in ([1.,0.,0.,.9],[1.,0.,0.,-1.],[float('nan'),0.,0.,1.],[1.,0.,0.,float('inf')]):
            try:G.coordinates(p.new_tensor([[bad]]),torch.ones(1,1,device=device,dtype=torch.bool),composite=composite)
            except FloatingPointError:pass
            else:raise ValueError('Genuinely invalid radiation input accepted')
    proof=dict(schema=E.SCHEMA,passed=True,device=str(device),cases=cases,mass_roundoff_units=worst,
               gradient_tolerance_ratio=ratio,invalid_inputs_rejected=True,independent_value_gradient=True)
    E.validate(proof)
    return proof
