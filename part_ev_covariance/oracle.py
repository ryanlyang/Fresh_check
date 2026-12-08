"""Independent scalar/NumPy finite programs and value-only converged references.

No production moment, root or packet helpers are imported. Complex perturbations
use ordinary transpose, direct bounded exponentials and no nonanalytic health code.
"""
import math
import numpy as np


def numpy_program(x,raw_score,valid,*,diagonal=False):
    x=np.asarray(x);raw_score=np.asarray(raw_score);valid=np.asarray(valid,dtype=bool)
    dtype=np.result_type(x,raw_score,np.float64);rows=x[valid].astype(dtype);scores=raw_score[valid].astype(dtype)
    n=len(rows);d=32
    if rows.shape!=(n,d) or not 1<=n<=128:raise ValueError('Reference requires nonempty <=128 rows,32 channels')
    probability=np.exp(2*np.tanh(scores));probability=probability/probability.sum()
    mass=.5/n+.5*probability;mass=mass/mass.sum()
    anchor=sum((r for r in rows),np.zeros(d,dtype=dtype))/n
    mu=anchor+sum((w*(r-anchor) for w,r in zip(mass,rows)),np.zeros(d,dtype=dtype))
    covariance=np.zeros((d,d),dtype=dtype)
    for w,r in zip(mass,rows):
        centered=r-mu
        covariance=covariance+w*np.outer(centered,centered)
    covariance=(covariance+covariance.T)/2
    tr=np.trace(covariance);neff=1/np.sum(mass*mass);alpha=.05+.45*d/(d+neff-1)
    used=np.diag(np.diag(covariance)) if diagonal else covariance
    s=(1-alpha)*used+(alpha*tr/d+2**-12)*np.eye(d,dtype=dtype)
    t=np.trace(s);a=s/t;y=a;z=np.eye(d,dtype=dtype);states=[]
    for _ in range(12):
        transform=(3*np.eye(d,dtype=dtype)-z@y)/2
        ny=y@transform;nz=transform@z
        y=(ny+ny.T)/2;z=(nz+nz.T)/2
        states.append((y.copy(),z.copy()))
    root=np.sqrt(t)*y
    svec=np.asarray([root[i,j]*(1 if i==j else math.sqrt(2)) for i in range(d) for j in range(i,d)])
    variance=np.sqrt(np.diag(covariance)+2**-12)-2**-6
    gvar=tr/(tr+d*2**-12);gsupp=(neff-1)/(neff+3)
    statistics=np.concatenate((mu,variance,np.asarray([
        np.log1p(n)/np.log(129),np.log1p(neff)/np.log(129),neff/n,alpha,np.log1p(tr)/np.log(33),gvar])))
    all_mass=np.zeros(len(x),dtype=dtype);all_mass[valid]=mass
    return dict(pi=all_mass,mu=mu,covariance=covariance,trace=tr,neff=neff,alpha=alpha,
        regularized=s,normalized=a,root=root,ns_inverse_iterate=z,statistics=statistics,
        svec=svec,gate=gvar*gsupp,stages=states)


def converged(s):
    """Value-only independent principal root; no eigenvector autograd."""
    values,q=np.linalg.eigh(np.asarray(s,dtype=np.float64))
    if np.any(values<=0):raise ValueError('Converged oracle expects SPD input')
    return (q*np.sqrt(values))@q.T


def frechet(s,direction):
    from scipy.linalg import solve_sylvester
    r=converged(s)
    return solve_sylvester(r,r,np.asarray(direction,dtype=np.float64))


def torch_core(x,raw_score,valid,*,diagonal=False):
    """Independent explicit weighted outer products and unsegmented finite autograd.

    This slow reference is disposable; it is not an implementation switch for production.
    """
    import torch
    records=[]
    for xx,ss,mask in zip(x,raw_score,valid):
        rows=[xx[k].double() for k in range(len(xx)) if bool(mask[k])]
        scores=torch.stack([ss[k].double() for k in range(len(xx)) if bool(mask[k])])
        n=len(rows);one=torch.eye(32,device=x.device,dtype=torch.float64)
        e=(2*scores.tanh()).exp();q=e/e.sum();p=.5/n+.5*q;p=p/p.sum()
        anchor=sum(rows)/n;mu=anchor+sum(p[k]*(r-anchor) for k,r in enumerate(rows))
        c=sum(p[k]*torch.outer(r-mu,r-mu) for k,r in enumerate(rows));c=(c+c.T)/2
        tr=c.diag().sum();neff=1/p.square().sum();alpha=.05+.45*32/(32+neff-1)
        used=torch.diag(c.diag()) if diagonal else c
        s=(1-alpha)*used+(alpha*tr/32+2**-12)*one;t=s.diag().sum();a=s/t;y=a;z=one
        for _ in range(12):
            transform=(3*one-z@y)/2;ny=y@transform;nz=transform@z
            y=(ny+ny.T)/2;z=(nz+nz.T)/2
        r=t.sqrt()*y;variance=(c.diag()+2**-12).sqrt()-2**-6
        gvar=tr/(tr+32*2**-12);gsupp=(neff-1)/(neff+3)
        stats=torch.cat((mu,variance,torch.stack((x.new_tensor(math.log1p(n)/math.log(129),dtype=torch.float64),
            torch.log1p(neff)/math.log(129),neff/n,alpha,torch.log1p(tr)/math.log(33),gvar))))
        zeros=torch.zeros_like(ss,dtype=torch.float64);positions=mask.nonzero().flatten();pi=zeros.scatter(0,positions,p)
        qp=zeros.scatter(0,positions,q);safe=torch.where(mask[:,None],xx.double(),torch.zeros_like(xx,dtype=torch.float64))
        moment=dict(x=safe,score=2*ss.double().tanh(),q=qp,pi=pi,n=x.new_tensor(n,dtype=torch.float64),
            neff=neff,mu=mu,covariance=c,trace=tr,variance_scale=variance,
            mass_error=(p.sum()-1).abs(),floor_slack=(p-.5/n).min(),skew=tr*0,
            diagonal_repairs=torch.zeros((),device=x.device,dtype=torch.long))
        records.append(dict(moment=moment,root=r,ns_inverse_iterate=z,regularized=s,normalized=a,
            trace_regularized=t,alpha=alpha,statistics=stats,gate=gvar*gsupp,gvar=gvar,gsupp=gsupp,
            used_covariance=used,root_residual=torch.linalg.matrix_norm(r@r-s)/torch.linalg.matrix_norm(s),
            coupled_residual=torch.linalg.matrix_norm(one-z@y)/math.sqrt(32)))
    def stack(rows):
        return {k:stack([r[k] for r in rows]) if isinstance(rows[0][k],dict)
                else torch.stack([r[k] for r in rows]) for k in rows[0]}
    return stack(records)


def collision_views(magnitude=1.):
    plus=np.zeros((4,32));plus[:,:2]=[[.5,.5],[-.5,-.5],[.25,.25],[-.25,-.25]]
    minus=plus.copy();minus[:,1]*=-1
    # A same-variance, lower-correlation example, independent of sign alone.
    mixed=plus.copy();mixed[2:,1]*=-1
    return plus,minus,mixed
