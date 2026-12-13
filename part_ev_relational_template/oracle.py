"""Independent tiny references. Never imports production mathematical helpers."""
from types import SimpleNamespace
import heapq
import math
import numpy as np
import torch

def views(hidden,context,valid,state):
    """Independent FP64 affine-normalization/projection/budget arithmetic."""
    h=torch.where(valid[...,None],hidden,0.)
    def linear(x,prefix):return x@state[prefix+'.weight'].T+state[prefix+'.bias']
    def gelu(x):return .5*x*(1+torch.erf(x/math.sqrt(2)))
    def normalize(x):return x/(x.square().sum(-1,keepdim=True)+1e-8).sqrt()
    h=(h-h.mean(-1,keepdim=True))/(h.var(-1,unbiased=False,keepdim=True)+1e-5).sqrt()
    h=h*state['norm.weight']+state['norm.bias']
    x=normalize(linear(gelu(linear(h,'particle_hidden')),'particle_out'))
    x=torch.where(valid[...,None],x,0.);atoms=normalize(state['atoms'])
    count=valid.sum(-1).to(x.dtype)
    scores=2*linear(x,'source_score').squeeze(-1).tanh()
    exponent=torch.where(valid,scores.exp(),0.)
    a=torch.where(valid,.5/count[:,None]+.5*exponent/exponent.sum(-1,keepdim=True),0.)
    raw=(2*state['target_logits'].tanh()).exp()
    proportions=.5/8+.5*raw/raw.sum(-1,keepdim=True)
    probability=linear(x.sum(1)/count[:,None],'delta_score').squeeze(-1).sigmoid()
    delta=.1+.3*probability
    b=torch.cat((delta[:,None,None].expand(-1,10,1),proportions[None]*(1-delta[:,None,None])),-1)
    foreground=1-torch.einsum('bnd,ckd->bcnk',x,atoms)
    background=1+.5*linear(x,'background_score').squeeze(-1).tanh()
    costs=torch.cat((background[:,None,:,None].expand(-1,10,-1,-1),foreground),-1)
    costs=torch.where(valid[:,None,:,None],costs,0.)
    return x,atoms,a,b,proportions,delta,costs,gelu(linear(context,'context')),probability

def dense_relations(x,features,valid):
    x=torch.where(valid[...,None],x,0.);features=torch.where(valid[...,None],features,0.)
    rows=[]
    for batch in range(len(x)):
        eta,phi=features[batch,:,15],features[batch,:,16]
        d=(eta[:,None]-eta[None,:]).square()+4*torch.sin((phi[:,None]-phi[None,:])/2).square()
        rs=[d/(.16+d),(features[batch,:,11,None]-features[batch,None,:,11]).square()/4,
            (features[batch,:,13,None]-features[batch,None,:,13]).square()/4,
            (1-x[batch]@x[batch].T)/2]
        pair=valid[batch,:,None]&valid[batch,None,:]&~torch.eye(len(eta),dtype=torch.bool,device=x.device)
        rows.append(torch.stack([torch.where(pair,r,0.) for r in rs]))
    return torch.stack(rows)

def moments(edges):
    rows=[];seconds=[]
    for c in range(len(edges)):
        bank={};index=0
        for k in range(8):
            for l in range(k,8):bank[k,l]=bank[l,k]=edges[c,index].sigmoid();index+=1
        half=edges.new_full((4,),.5);third=edges.new_full((4,),1/3)
        rows.append(torch.stack([torch.stack([half if k==0 or l==0 else bank[k-1,l-1] for l in range(9)]) for k in range(9)]).permute(2,0,1))
        seconds.append(torch.stack([torch.stack([third if k==0 or l==0 else bank[k-1,l-1].square() for l in range(9)]) for k in range(9)]).permute(2,0,1))
    return torch.stack(rows),torch.stack(seconds)

def quadratic(p,r,beta,nu,a,valid,*,return_w=False):
    """Explicit [i,j,k,l] summands on tiny fixtures only (all pair types)."""
    energies=[];allw=[]
    for batch in range(len(p)):
        h=a[batch].sum().square()-a[batch].square().sum()+1/16
        cs=[];cws=[]
        for c in range(p.shape[1]):
            channels=[];ws=[]
            for channel in range(4):
                observed=r[batch,channel]
                elementary=observed[:,:,None,None].square()-2*observed[:,:,None,None]*beta[c,channel]+nu[c,channel]
                pair=valid[batch,:,None]&valid[batch,None,:]&~torch.eye(len(observed),dtype=torch.bool,device=p.device)
                elementary=torch.where(pair[:,:,None,None],elementary,0.)
                energy=torch.einsum('ik,jl,ijkl->',p[batch,c],p[batch,c],elementary)/(4*h)
                channels.append(energy)
                ws.append(torch.einsum('jl,ijkl->ik',p[batch,c],elementary))
            cs.append(torch.stack(channels));cws.append(torch.stack(ws))
        energies.append(torch.stack(cs));allw.append(torch.stack(cws))
    e=torch.stack(energies);w=torch.stack(allw)
    return (e.sum(-1),w,e) if return_w else e.sum(-1)

def finite(cost,a,b,valid,r,beta,nu,*,checkpointed=False,**_):
    p=a[:,None,:,None]*b[:,:,None,:];history=[]
    safe_a=torch.where(valid,a,1.)[:,None,:,None]
    mask=valid[:,None,:,None]
    for _ in range(8):
        _,w,_=quadratic(p.double(),r.double(),beta.double(),nu.double(),a.double(),valid,return_w=True)
        h=a.double().sum(-1).square()-a.double().square().sum(-1)+1/16
        g=cost+((2*w.sum(2))/(4*h[:,None,None,None])).to(cost.dtype)
        # Primal scaling, no production log duals/gauge/checkpoint helpers.
        kernel=torch.where(mask,((torch.where(mask,p,1.).log()+.25*(safe_a.log()+b[:,:,None,:].log())-g)/1.25).exp(),0.)
        for _ in range(32):
            kernel=kernel*torch.where(mask,a[:,None,:,None]/torch.where(mask,kernel.sum(-1,keepdim=True),1.),0.)
            kernel=kernel*(b/kernel.sum(-2))[:,:,None,:]
        p=kernel;history.append(p)
    logp=torch.where(mask,torch.where(mask,p,1.).log(),-torch.inf)
    return SimpleNamespace(plan=p,log_plan=logp,history=history,healthy=torch.ones_like(b[...,0],dtype=torch.bool))

def kl(p,q):
    positive=p>0
    return (torch.where(positive,p*torch.where(positive,p/q,1.).log(),0.)-p+q).sum((-1,-2))

def summaries(x,t,a,b,bhat,delta,valid,cost,p,logp,r,beta,nu):
    """Separate explicit summary assembly, including finite-column correction."""
    dtype=torch.float64;x=x.double();t=t.double();a=a.double();b=b.double();p=p.double();cost=cost.double()
    safe_a=torch.where(valid,a,1.);logbase=safe_a[:,None,:,None].log()+b[:,:,None,:].log()
    scores=torch.where(valid[:,None,:,None],safe_a[:,None,:,None].log()-cost/.25,-torch.inf)
    logz=torch.logsumexp(scores,2);logq=b.log()[:,:,None,:]+scores-logz[:,:,None,:]
    q=logq.exp();u=p.sum(-1);v=p.sum(-2)
    qq,w,_=quadratic(p,r,beta,nu,a,valid,return_w=True)
    qref=quadratic(q,r,beta,nu,a,valid)
    base=a[:,None,:,None]*b[:,:,None,:]
    actual_log_p=torch.where(valid[:,None,:,None],p,1.).log()
    actual_log_q=torch.where(valid[:,None,:,None],q,1.).log()
    ekl=(p*torch.where(valid[:,None,:,None],actual_log_p-logbase,0.)-p+base).sum((-1,-2))
    comp=(p*(actual_log_p-actual_log_q)-p+q).sum((-1,-2))*.25
    fcol=-.25*(b*logz).sum(-1)+.25*(a.sum(-1)[:,None]*b.sum(-1)-b.sum(-1))
    n=valid.sum(-1).double();h=a.sum(-1).square()-a.square().sum(-1)+1/16
    cond=p[...,1:]/v[:,:,None,1:]
    bary=torch.einsum('bcnk,bnd->bckd',cond,x)-t[None]
    unary=(cond*cost[...,1:]).sum(2)
    eff=1/cond.square().sum(2)
    ent=-(cond*torch.where(valid[:,None,:,None],torch.where(valid[:,None,:,None],cond,1.).log(),0.)).sum(2)
    support=v*u.sum(-1)[...,None]-(p*u[...,None]).sum(2)
    mismatch=torch.stack([(p*w[:,:,rindex]).sum(2)/(support+v/16) for rindex in range(4)],-1)
    coverage=(cond*torch.sigmoid((.5-cost[...,1:])/.1)).sum(2)
    features=torch.cat([bary,unary[...,None],eff.log1p()[...,None]/math.log(129),ent[...,None]/n.clamp_min(2).log()[:,None,None,None],
        bhat.double()[None,:,:,None].expand(len(p),-1,-1,-1),mismatch[:,:,1:],(support[...,1:]/v[...,1:])[...,None],coverage[...,None]],-1)
    node=(p*cost).sum((-1,-2));fg=p[...,1:].sum(-1)
    scalars=torch.stack([node,qq,.25*ekl,fcol,comp,qq-qref,delta.double()[:,None].expand_as(qq),
        n.log1p()[:,None].expand_as(qq)/math.log(129),((h-1/16)/h)[:,None].expand_as(qq),
        (coverage*bhat.double()).sum(-1),(p[...,1:]*cost[...,1:]).sum((-1,-2))/(1-delta.double()[:,None]),
        (fg.sum(-1).square()-fg.square().sum(-1))/h[:,None]],-1)
    return features,scalars

def converged_surrogate(g,a,b,previous,*,tolerance=1e-12,ceiling=100000):
    """Balanced positive FP64 inputs only: never repairs rounded mass totals."""
    g,a,b,previous=[np.asarray(v,dtype=np.float64) for v in (g,a,b,previous)]
    if abs(a.sum()-b.sum())>1e-14:raise ValueError('Unequal total masses cannot satisfy exact constraints')
    kernel=np.exp((np.log(previous)+.25*np.log(a[:,None]*b[None,:])-g)/1.25)
    p=kernel.copy()
    for count in range(ceiling):
        p*=a[:,None]/p.sum(1)[:,None];p*=b[None,:]/p.sum(0)[None,:]
        error=max(np.abs(p.sum(1)-a).max(),np.abs(p.sum(0)-b).max())
        if error<=tolerance:break
    else:raise ValueError('Converged surrogate reference unresolved')
    gradient=g+.25*np.log(p/(a[:,None]*b[None,:]))+np.log(p/previous)
    stationarity=gradient-gradient[:,[0]]-gradient[[0],:]+gradient[0,0]
    if np.abs(stationarity).max()>1e-9:raise ValueError('Surrogate KKT failure')
    value=(g*p+.25*(p*np.log(p/(a[:,None]*b[None,:]))-p+a[:,None]*b[None,:])+p*np.log(p/previous)-p+previous).sum()
    return p,float(value),dict(sweeps=count+1,residual=float(error),stationarity=float(np.abs(stationarity).max()))

def constrained_surrogate(g,a,b,previous):
    from scipy.optimize import minimize
    from scipy.linalg import null_space
    a,b=np.asarray(a),np.asarray(b);g=np.asarray(g);previous=np.asarray(previous)
    if abs(a.sum()-b.sum())>1e-14:raise ValueError('Unequal mass totals')
    shape=g.shape
    def value(flat):
        p=flat.reshape(shape)
        return np.sum(g*p+.25*(p*np.log(p/(a[:,None]*b))-p+a[:,None]*b)+p*np.log(p/previous)-p+previous)
    def jac(flat):
        p=flat.reshape(shape);return (g+.25*np.log(p/(a[:,None]*b))+np.log(p/previous)).ravel()
    matrix=[];target=[]
    for i in range(shape[0]):
        row=np.zeros(shape);row[i]=1;matrix.append(row.ravel());target.append(a[i])
    for j in range(shape[1]-1):
        row=np.zeros(shape);row[:,j]=1;matrix.append(row.ravel());target.append(b[j])
    matrix=np.array(matrix);target=np.array(target)
    base=(a[:,None]*b/a.sum()).ravel()
    result=minimize(value,base,jac=jac,bounds=[(1e-14,None)]*g.size,
        constraints=[dict(type='eq',fun=lambda v:matrix@v-target,jac=lambda v:matrix)],method='SLSQP',options=dict(ftol=1e-13,maxiter=10000))
    p=result.x.reshape(shape)
    if not result.success or max(abs(p.sum(1)-a).max(),abs(p.sum(0)-b).max())>1e-10:raise ValueError('Constrained primal reference unresolved')
    # Refine in the exact feasible affine tangent space with a separately
    # constructed positive-definite entropic Hessian, not matrix scaling.
    tangent=null_space(matrix)
    flat=base+tangent@(tangent.T@(result.x-base))
    for _ in range(50):
        gradient=tangent.T@jac(flat)
        if np.max(np.abs(gradient),initial=0.)<=1e-12:break
        hessian=tangent.T@((1.25/flat)[:,None]*tangent)
        delta=tangent@np.linalg.solve(hessian,-gradient)
        step=min(1.,min((-0.99*flat[delta<0]/delta[delta<0]),default=1.))
        flat=flat+step*delta
    else:raise ValueError('Independent primal Newton refinement unresolved')
    p=flat.reshape(shape)
    if min(p.ravel())<=0 or max(abs(p.sum(1)-a).max(),abs(p.sum(0)-b).max())>1e-12:raise ValueError('Refined primal feasibility failed')
    # Independently check stationarity against the nonredundant tangent space.
    grad=jac(flat).reshape(shape);kkt=grad-grad[:,[0]]-grad[[0],:]+grad[0,0]
    if abs(kkt).max()>1e-10:raise ValueError('Constrained primal KKT failure')
    return p,float(value(flat))

def continuous_2x2(a,b,quadratic_coefficients,node,*,epsilon=.25,tolerance=1e-9,ceiling=1000000):
    """Certified interval lower bounds for quadratic + separable entropy."""
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if len(a)!=2 or len(b)!=2 or abs(a.sum()-b.sum())>1e-14:raise ValueError('Balanced 2x2 only')
    lo=max(0.,b[0]-a[1]);hi=min(a[0],b[0]);q2,q1,q0=quadratic_coefficients
    alpha=np.array([1.,-1.,-1.,1.]);offset=np.array([0.,a[0],b[0],a[1]-b[0]])
    reference=(a[:,None]*b).ravel();node=np.asarray(node).ravel()
    def entropy(x,ref):return 0. if x==0 else x*math.log(x/ref)
    def val(t):
        p=alpha*t+offset
        return q2*t*t+q1*t+q0+float(node@p)+epsilon*sum(entropy(max(0.,v),ref)-v+ref for v,ref in zip(p,reference))
    # Roundoff allowance scales with all analytic terms. This is a floating-
    # arithmetic certificate, not an exact-real interval arithmetic library.
    allowance=1e-13*(1+abs(q2)+abs(q1)+abs(q0)+abs(node).sum()+reference.sum())
    def lower(l,h):
        aa=q2;bb=q1+float(node@alpha);cc=q0+float(node@offset)
        points=[l,h]
        if aa>0 and l<-bb/(2*aa)<h:points.append(-bb/(2*aa))
        lowerq=min(aa*t*t+bb*t+cc for t in points)
        for k in range(4):
            x,y=sorted([alpha[k]*l+offset[k],alpha[k]*h+offset[k]])
            optimal=min(max(reference[k],max(0.,x)),max(0.,y))
            lowerq+=epsilon*(entropy(optimal,reference[k])-optimal+reference[k])
        return lowerq-allowance
    best=min((val(t),t) for t in (lo,hi,(lo+hi)/2));queue=[(lower(lo,hi),lo,hi)]
    for steps in range(ceiling):
        bound,l,h=heapq.heappop(queue)
        if best[0]+allowance-bound<=tolerance:return dict(lower=float(bound),upper=float(best[0]+allowance),t=float(best[1]),intervals=steps+1,certified=True)
        mid=(l+h)/2
        for left,right in ((l,mid),(mid,h)):
            candidate=((left+right)/2);best=min(best,(val(candidate),candidate))
            heapq.heappush(queue,(lower(left,right),left,right))
    raise ValueError('Continuous global reference unresolved at hard ceiling')
