"""Independent primal scaling and constrained primal references, tiny fixtures."""
import numpy as np
import torch
from .config import SCIENCE
from .matching import PlanResult


def primal_scaling(cost,source,target,valid,*,checkpointed=False,sweeps=None):
    """Direct multiplicative scaling, no production log loop or gauge."""
    kernel=torch.exp(-cost/SCIENCE['entropy'])
    v=torch.ones_like(target)
    for _ in range(SCIENCE['sweeps'] if sweeps is None else sweeps):
        denominator=(kernel*v[:,:,None,:]).sum(-1)
        u=torch.where(valid[:,None,:],source[:,None,:]/denominator,0.)
        v=target/(kernel*u[:,:,:,None]).sum(-2)
    p=kernel*u[:,:,:,None]*v[:,:,None,:]
    log_p=torch.where(valid[:,None,:,None],p.clamp_min(torch.finfo(p.dtype).tiny).log(),-torch.inf)
    rows=torch.where(valid[:,None,:],(p.sum(-1)-source[:,None,:]).abs()/source[:,None,:].clamp_min(1e-30),0.).amax(-1)
    cols=((p.sum(-2)-target).abs()/target).amax(-1)
    return PlanResult(p,log_p,rows,cols,torch.isfinite(p).all((-1,-2))&(rows<=1e-3)&(cols<=2e-5))


def converged(cost,a,b,*,tolerance=1e-12,ceiling=100000):
    """CPU FP64 reference; a hard ceiling is a failure, never a success flag."""
    c=np.asarray(cost,dtype=np.float64)
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    kernel=np.exp(-c/SCIENCE['entropy']);v=np.ones_like(b)
    for step in range(ceiling):
        u=a/(kernel@v);v=b/(kernel.T@u);p=u[:,None]*kernel*v[None,:]
        error=max(np.max(np.abs(p.sum(1)-a)/a),np.max(np.abs(p.sum(0)-b)/b))
        if error<=tolerance:return p,objective(p,c,a,b),step+1
    raise ValueError('Independent converged reference hit iteration ceiling')


def objective(p,c,a,b):
    p=np.asarray(p,dtype=np.float64)
    if np.any(p<=0):raise ValueError('Strictly positive tiny primal fixture required')
    return float(np.sum(p*c)+SCIENCE['entropy']*np.sum(p*np.log(p/(a[:,None]*b[None,:]))))


def constrained_primal(cost,a,b):
    """Independent SLSQP constrained P; validates feasibility and KKT residual."""
    from scipy.optimize import minimize,brentq
    c=np.asarray(cost,dtype=np.float64);a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    n,k=c.shape
    if (n,k)==(2,2):
        low=max(0.,a[0]+b[0]-1);high=min(a[0],b[0])
        def plan(t):return np.array([[t,a[0]-t],[b[0]-t,1-a[0]-b[0]+t]])
        def derivative(t):
            p=plan(t)
            g=c+SCIENCE['entropy']*(np.log(p/(a[:,None]*b[None,:]))+1)
            return g[0,0]-g[0,1]-g[1,0]+g[1,1]
        margin=1e-14
        root=brentq(derivative,low+margin,high-margin,xtol=1e-14)
        p=plan(root)
    else:
        matrix=[]
        for i in range(n):
            row=np.zeros((n,k));row[i,:]=1;matrix.append(row.ravel())
        for j in range(k-1):
            row=np.zeros((n,k));row[:,j]=1;matrix.append(row.ravel())
        matrix=np.array(matrix);rhs=np.r_[a,b[:-1]]
        def fun(v):return objective(v.reshape(n,k),c,a,b)
        def jac(v):return (c+SCIENCE['entropy']*(np.log(v.reshape(n,k)/(a[:,None]*b[None,:]))+1)).ravel()
        result=minimize(fun,np.outer(a,b).ravel(),jac=jac,method='SLSQP',
            constraints=[dict(type='eq',fun=lambda v:matrix@v-rhs,jac=lambda _:matrix)],
            bounds=[(1e-14,None)]*(n*k),options=dict(ftol=1e-13,maxiter=2000))
        if not result.success:raise ValueError('Independent constrained primal failed: '+result.message)
        p=result.x.reshape(n,k)
    if max(np.max(np.abs(p.sum(1)-a)),np.max(np.abs(p.sum(0)-b)))>1e-9:
        raise ValueError('Constrained primal infeasible')
    gradient=c+SCIENCE['entropy']*(np.log(p/(a[:,None]*b[None,:]))+1)
    stationarity=gradient-gradient[:,:1]-gradient[:1,:]+gradient[0,0]
    if np.max(np.abs(stationarity))>2e-5:raise ValueError('Constrained primal KKT failed')
    return p,objective(p,c,a,b)


def explicit_summaries(x,atoms,a,b,proportions,delta,valid,cost,result,reference):
    """Per-jet/class/atom loops, independent of production summary reductions."""
    all_features=[];all_scalars=[]
    for jet in range(len(x)):
        ids=valid[jet].nonzero().flatten();feature_rows=[];scalar_rows=[]
        for cls in range(cost.shape[1]):
            p=result.plan[jet,cls,ids];c=cost[jet,cls,ids];log_p=result.log_plan[jet,cls,ids]
            total=(p*c).sum()
            jp=total+SCIENCE['entropy']*(p*(log_p-a[jet,ids,None].log()-b[jet,cls,None,:].log())).sum()
            jq=-SCIENCE['entropy']*sum(b[jet,cls,k]*torch.logsumexp(
                a[jet,ids].log()-c[:,k]/SCIENCE['entropy'],0) for k in range(c.shape[-1]))
            atoms_out=[]
            for k in range(1,c.shape[-1]):
                conditional=p[:,k]/p[:,k].sum()
                mean=sum(conditional[i]*x[jet,j] for i,j in enumerate(ids))
                energy=(conditional*c[:,k]).sum()
                effective=conditional.square().sum().reciprocal()
                entropy=-(conditional*conditional.log()).sum()
                atoms_out.append(torch.cat((mean-atoms[cls,k-1],torch.stack((energy,
                    effective.log1p()/np.log(129),entropy/np.log(max(len(ids),2)),proportions[cls,k-1])))))
            feature_rows.append(torch.stack(atoms_out))
            scalar_rows.append(torch.stack((total,jq,jp-jq,(p[:,1:]*c[:,1:]).sum()/(1-delta[jet]),
                delta[jet],torch.as_tensor(np.log1p(len(ids))/np.log(129),dtype=x.dtype,device=x.device))))
        all_features.append(torch.stack(feature_rows));all_scalars.append(torch.stack(scalar_rows))
    return torch.stack(all_features),torch.stack(all_scalars)
