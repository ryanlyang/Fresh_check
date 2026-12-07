"""Slow independent conditional references, never a producer certification."""
import math
import numpy as np
import torch


def helix_root(vertex,u,normal,cot,curvature):
    """Numerically reconstruct perigee + arc from a 3-D helix, not the fast map."""
    from scipy.optimize import root
    vertex=np.asarray(vertex);u=np.asarray(u);normal=np.asarray(normal)
    ez=np.array([0.,0.,1.]);x=float(vertex@u)
    def displacement(arc):
        theta=curvature*arc
        if abs(curvature)<1e-14:return arc*u
        return math.sin(theta)/curvature*u+2*math.sin(theta/2)**2/curvature*normal
    def equations(z):
        d0,dz,arc=z
        return d0*normal+displacement(arc)+(dz+cot*arc)*ez-vertex
    answer=root(equations,[float(vertex@normal),float(vertex[2]-cot*x),x],tol=1e-11)
    if np.max(np.abs(equations(answer.x)))>1e-9:raise ValueError('Independent helix root failed')
    return answer.x[:2]


def scalar_residual(w,m,b,n):
    """Independent autograd scalar map; includes all branches, no fast Jacobian."""
    v=20*w/(1+sum(w[d]**2 for d in range(3))).sqrt()
    x=sum(m.u[b,n,d]*v[d] for d in range(3));y=sum(m.normal[b,n,d]*v[d] for d in range(3))
    k=m.curvature[b,n];z=k*x
    # This reference is for ordinary fixtures; exact-zero curvature uses the
    # differentiable zero-field limit rather than an undefined asin(z)/z.
    if abs(float(z.detach()))<1e-3:
        factor=1+z*z/6+3*z**4/40+5*z**6/112
    else:factor=z.asin()/z
    predictions=torch.stack((y-k*x*x/(1+(1-z*z).sqrt()),v[2]-m.cot[b,n]*x*factor)).tanh()
    rows=[]
    for c in range(2):
        t=m.observed[b,n,c];p=predictions[c];h=2**-12;boundary=1-2**-20
        if t>=boundary:a=boundary-p;sign=-1
        elif t<=-boundary:a=p+boundary;sign=1
        else:rows.append((p-t)/m.scale[b,n,c]*m.usable[b,n,c]);continue
        if a<=0:value=a*0
        elif a<h:value=h*((a/h)**3-(a/h)**4/2)
        else:value=a-h/2
        rows.append(sign*value/m.scale[b,n,c]*m.usable[b,n,c])
    return torch.stack(rows)


def explicit_tangent(w,a,m,*,exclude=None):
    """Row-by-row autograd Jacobians; explicit other-row reconstruction."""
    batches=[]
    for b in range(w.shape[0]):
        slots=[]
        for k in range(w.shape[1]):
            wk=w[b,k]
            z=1+sum(a[b,k,n]*m.usable[b,n].sum() for n in range(a.shape[-1]))
            g=torch.zeros(3,3,dtype=w.dtype,device=w.device);bb=.001*wk
            for n in range(a.shape[-1]):
                if n==exclude:continue
                rr=scalar_residual(wk,m,b,n)
                j=torch.autograd.functional.jacobian(lambda value:scalar_residual(value,m,b,n),wk,create_graph=True)
                for c in range(2):
                    weight=a[b,k,n]*m.usable[b,n,c]/(1+rr[c]**2/4).sqrt()/z
                    g=g+weight*j[c,:,None]*j[c,None,:]
                    bb=bb+weight*j[c]*rr[c]
            slots.append((g,bb))
        batches.append(slots)
    return torch.stack([torch.stack([s[0] for s in b]) for b in batches]),torch.stack([torch.stack([s[1] for s in b]) for b in batches])


def finite_fit(logits,m):
    priors=logits.new_tensor([.05,.05,.05,.05,.5,.3]).double().log();logits=logits.double()
    def assign(cost):
        value=(logits+priors-.5*cost).softmax(-1)
        u=torch.zeros_like(value);u[...,-1]=1
        return torch.where(m.valid[...,None],torch.where(m.eligible[...,None],value,u),torch.zeros_like(value))
    a=assign(torch.zeros_like(logits));w=logits.new_zeros(logits.shape[0],4,3,requires_grad=True)
    eye=torch.eye(3,dtype=w.dtype,device=w.device)
    for round_index in range(3):
        for _ in range(3):
            g,b=explicit_tangent(w,a[...,:4].transpose(1,2),m)
            eta=.001+.001*g.diagonal(dim1=-2,dim2=-1).sum(-1)/3
            matrix=g+(.001+eta)[...,None,None]*eye
            delta=torch.linalg.solve(matrix,-b)
            w=w+.25*delta/(.25**2+delta.square().sum(-1,keepdim=True)).sqrt()
        if round_index<2:
            cost=[]
            for bi in range(w.shape[0]):
                tracks=[]
                for n in range(logits.shape[1]):
                    slot_cost=[]
                    for k in range(5):
                        ww=w[bi,k] if k<4 else torch.zeros_like(w[bi,0])
                        rr=scalar_residual(ww,m,bi,n)
                        rho=4*((1+rr.square()/4).sqrt()-1)
                        c=rho.sum()/m.usable[bi,n].sum().clamp_min(1)
                        slot_cost.append(20*(c/20).tanh())
                    tracks.append(torch.stack(slot_cost+[w.new_tensor(2.)]))
                cost.append(torch.stack(tracks))
            a=assign(torch.stack(cost))
    return w,a


def nonlinear_fit(m,weights,*,exclude=None):
    """Converged nonlinear CPU reference, NOT the finite nine-step method."""
    from scipy.optimize import minimize
    def objective(array):
        w=torch.tensor(array,dtype=torch.float64,requires_grad=True)
        keep=[n for n in range(weights.numel()) if n!=exclude]
        z=1+sum(weights[n]*m.usable[0,n].sum() for n in keep)
        total=.001*w.square().sum()/2
        for n in keep:
            r=scalar_residual(w,m,0,n);rho=4*((1+r.square()/4).sqrt()-1)
            total=total+weights[n]*rho.sum()/z
        grad=torch.autograd.grad(total,w)[0]
        return float(total.detach()),grad.detach().numpy()
    answer=minimize(objective,np.zeros(3),jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':500})
    if not np.isfinite(answer.fun):raise ValueError('Nonlinear reference failed')
    return dict(w=answer.x,objective=answer.fun,gradient_norm=float(np.linalg.norm(answer.jac)),converged=bool(answer.success))
