"""Small, independent value/gradient references with reconstructible witnesses."""
import math
import numpy as np
import torch
from . import oracle
from .matching import direction,match
from .relations import make_relation_operators,template_moments,apply_relation
from .objective import relation_terms,objective
from .summaries import assemble_features

def comparison(actual,reference,rtol=1e-8,atol=1e-10):
    a=actual.detach().double().flatten();b=reference.detach().double().flatten()
    if not a.numel() or a.shape!=b.shape or not bool(torch.isfinite(a).all()&torch.isfinite(b).all()):raise ValueError('Incomplete/nonfinite comparison')
    error=(a-b).abs();ratios=error/(atol+rtol*b.abs());index=int(ratios.argmax())
    if float(ratios[index])>1:raise ValueError(f'Independent comparison failed: {float(ratios[index])}')
    return dict(actual=float(a[index]),reference=float(b[index]),maximum_error=float(error.max()),
        maximum_tolerance_ratio=float(ratios[index]),rtol=rtol,atol=atol,elements=a.numel())

def primitive(n,*,device='cpu',seed=51):
    g=torch.Generator().manual_seed(seed+n)
    x=direction(torch.randn(1,n,32,generator=g,dtype=torch.float64)).to(device)
    f=torch.randn(1,n,17,generator=g,dtype=torch.float64).to(device);f[...,[11,13]]=f[...,[11,13]].tanh()
    valid=torch.ones(1,n,device=device,dtype=torch.bool)
    if n>2:valid[0,1::4]=False
    al=torch.randn(1,n,generator=g,dtype=torch.float64).to(device).requires_grad_()
    bl=torch.randn(1,1,3,generator=g,dtype=torch.float64).to(device).requires_grad_()
    a=torch.where(valid,.5/valid.sum(-1,keepdim=True)+.5*torch.where(valid,2*al.tanh(),-torch.inf).softmax(-1),0.)
    b=.1+.9*(2*bl.tanh()).softmax(-1);b=b/b.sum(-1,keepdim=True)
    edges=torch.randn(1,36,4,generator=g,dtype=torch.float64).to(device).requires_grad_()
    beta,nu=template_moments(edges);beta=beta[...,:3,:3];nu=nu[...,:3,:3]
    raw=a[:,None,:,None]*b[:,:,None,:]
    p=(raw*(1+.05*torch.arange(raw.numel(),device=raw.device,dtype=raw.dtype).cos().reshape_as(raw))).detach().requires_grad_()
    return x,f,valid,a,b,edges,beta,nu,p,al,bl

def algebra_case(n,device):
    x,f,v,a,b,e,beta,nu,p,al,bl=primitive(n,device=device)
    x=x.requires_grad_();f=f.requires_grad_()
    structured=make_relation_operators(x,f,v);dense=oracle.dense_relations(x,f,v)
    fast=relation_terms(p,structured,beta,nu,a,v)
    energy,w,channels=oracle.quadratic(p,dense,beta,nu,a,v,return_w=True)
    witnesses={'energy':comparison(fast.energy,energy),'channels':comparison(fast.channel_energy,channels)}
    for r in range(4):
        witnesses['W'+str(r)]=comparison(fast.w[r],w[:,:,r])
        direct=dense[:,r]@p[:,0]
        witnesses['operator'+str(r)]=comparison(apply_relation(p,structured[0],structured[2],r)[:,0],direct)
    # Gradient includes h, observed semantics, tracking and template moments.
    inputs=(p,x,f,al,e)
    ga=torch.autograd.grad(fast.energy.sum(),inputs,retain_graph=True,allow_unused=False)
    gb=torch.autograd.grad(energy.sum(),inputs,retain_graph=True,allow_unused=False)
    for name,u,z in zip(('P','x','features','source_logits','edges'),ga,gb):witnesses['gradient_'+name]=comparison(u,z,1e-7,1e-9)
    if n==1:
        if fast.energy.count_nonzero() or fast.gradient.count_nonzero() or fast.support.count_nonzero():raise ValueError('Singleton relation identity')
    return dict(n=n,witnesses=witnesses,self_exclusion=True,all_background_pairs=True,within_atom=True)

def finite_case(n=3,*,dtype=torch.float64,device='cpu'):
    from .fixtures import core
    from .head import RelationalTemplateHead
    torch.manual_seed(509+n);h=RelationalTemplateHead(checkpointed=False).to(device=device,dtype=dtype)
    hidden,z,f,v=[t.to(device) for t in core(1,n,dtype=dtype)]
    x,t,a,b,prop,delta,cost,ctx,_=h.make_views_masses(hidden,z,v)
    relation=make_relation_operators(x,f,v);beta,nu=template_moments(h.edge_logits)
    dense=oracle.dense_relations(x.double(),f.double(),v)
    rb,rn=oracle.moments(h.edge_logits.double())
    fast=match(cost,a,b,v,relation,beta,nu,checkpointed=False,capture=True)
    slow=oracle.finite(cost,a,b,v,dense,rb,rn)
    rtol,atol=(1e-8,1e-10) if dtype==torch.float64 else (2e-4,2e-5)
    witnesses={'plan':comparison(fast.plan,slow.plan,rtol,atol)}
    for i,p in enumerate(slow.history):
        # Independent finite marginal evidence retained for each boundary.
        if not bool(torch.isfinite(p).all()):raise ValueError('Independent finite state nonfinite')
        witnesses['outer_'+str(i)]=comparison(fast.boundaries[i],p,rtol,atol)
    af,sc,health=assemble_features(x,t,a,b,prop,delta,v,cost,fast.plan,fast.log_plan,relation,beta,nu)
    rf,rs=oracle.summaries(x,t,a,b,prop,delta,v,cost,slow.plan,slow.log_plan,dense,rb,rn)
    witnesses.update(features=comparison(af,rf,rtol,atol),scalars=comparison(sc,rs,rtol,atol))
    if not bool(health.all()&fast.healthy.all()):raise ValueError('Finite boundary health')
    weights=torch.linspace(-.3,.7,af.numel(),device=device,dtype=torch.float64).reshape_as(af)
    loss=(af*weights).sum()+sc.square().sum();reference=(rf*weights).sum()+rs.square().sum()
    inputs=(h.atoms,h.edge_logits,h.target_logits,h.source_score.weight,h.delta_score.weight,h.background_score.weight,h.particle_out.weight)
    g1=torch.autograd.grad(loss,inputs,retain_graph=True);g2=torch.autograd.grad(reference,inputs,retain_graph=dtype==torch.float32)
    gr,ga=(1e-7,1e-9) if dtype==torch.float64 else (1e-3,2e-4)
    for i,(u,z) in enumerate(zip(g1,g2)):witnesses['gradient_'+str(i)]=comparison(u,z,gr,ga)
    promoted=None
    if dtype==torch.float32:
        high=oracle.finite(cost.double(),a.double(),b.double(),v,dense,rb,rn)
        hf,hs=oracle.summaries(x,t,a,b,prop,delta,v,cost,high.plan,high.log_plan,dense,rb,rn)
        promoted=dict(plan=comparison(fast.plan,high.plan,2e-4,2e-5),features=comparison(af,hf,2e-4,2e-5),scalars=comparison(sc,hs,2e-4,2e-5))
        gh=torch.autograd.grad((hf*weights).sum()+hs.square().sum(),inputs)
        for i,(u,z) in enumerate(zip(g1,gh)):promoted['gradient_'+str(i)]=comparison(u,z,1e-3,2e-4)
    # Generalized-KL gap includes the finite column correction.
    safe=torch.where(v,a,1.).double();scores=torch.where(v[:,None,:,None],safe[:,None,:,None].log()-cost.double()/.25,-torch.inf)
    logz=torch.logsumexp(scores,-2);column=fast.plan.double().sum(-2)-b.double()
    identity=sc[...,0]+sc[...,2]-sc[...,3]-sc[...,4]+.25*(column*logz).sum(-1)
    witnesses['gap_identity']=comparison(identity,torch.zeros_like(identity))
    return dict(n=n,dtype=str(dtype),witnesses=witnesses,promoted_reference=promoted,outer_rows=[float(v[0].detach().max()) for v in fast.history],outer_columns=[float(v[1].detach().max()) for v in fast.history])

def surrogate_checks():
    a=np.array([.3,.7]);b=np.array([.6,.4]);previous=a[:,None]*b
    g=np.array([[.2,1.3],[1.7,.4]])
    p,j,health=oracle.converged_surrogate(g,a,b,previous)
    q,k=oracle.constrained_surrogate(g,a,b,previous)
    proof=comparison(torch.tensor(p),torch.tensor(q))
    finite=previous.copy();kernel=np.exp((np.log(previous)+.25*np.log(previous)-g)/1.25)
    finite=kernel
    for _ in range(32):finite*=a[:,None]/finite.sum(1)[:,None];finite*=b[None,:]/finite.sum(0)[None,:]
    fv=np.sum(g*finite+.25*(finite*np.log(finite/previous)-finite+previous)+finite*np.log(finite/previous)-finite+previous)
    l1=float(abs(finite-p).sum());gap=abs(float(fv)-j)
    if l1>2e-3 or gap>2e-3 or abs(j-k)>1e-9:raise ValueError('Finite/converged/primal surrogate discrepancy')
    try:oracle.converged_surrogate(g,a,b+1e-7,previous)
    except ValueError:pass
    else:raise ValueError('Unequal rounded marginals silently repaired')
    return dict(witness=proof,objective_error=abs(j-k),finite_l1=l1,finite_objective_error=gap,health=health,unequal_mass_rejected=True)

def mechanism_checks(device=None):
    device=torch.device('cpu') if device is None else device
    # Equal unary evidence, equal edge histogram, different arrangements.
    dtype=torch.float64;n=4;a=torch.full((1,n),.25,device=device,dtype=dtype);b=torch.tensor([[[.2,.3,.5]]],device=device,dtype=dtype)
    valid=torch.ones(1,n,device=device,dtype=torch.bool);cost=torch.ones(1,1,n,3,device=device,dtype=dtype)
    beta=torch.tensor([[[[.5,.5,.5],[.5,.1,.8],[.5,.8,.3]]]*4],device=device,dtype=dtype);nu=beta.square()
    nu[:,:,0,:]=1/3;nu[:,:,:,0]=1/3
    results=[];proofs=[]
    for edges in (((0,1),(1,2),(2,3)),((0,1),(0,2),(0,3))):
        r=torch.zeros(1,4,n,n,device=device,dtype=dtype)
        for i,j in edges:r[:,0,i,j]=r[:,0,j,i]=1
        r[:,3]=.4*(1-torch.eye(4,device=device,dtype=dtype))
        r.requires_grad_()
        # Observed descriptors have fixed zero diagonals and symmetric free
        # coordinates. Apply the same domain projection before BOTH programs.
        canonical=(r+r.transpose(-1,-2))/2*(1-torch.eye(4,device=device,dtype=dtype))
        out=oracle.finite(cost,a,b,valid,canonical,beta,nu)
        dense=canonical[:,[0,3]];powers=torch.zeros(1,2,5,4,device=device,dtype=dtype);powers[:,:,0]=1
        fast=match(cost,a,b,valid,(dense,dense.square(),powers),beta,nu,checkpointed=False)
        weights=torch.arange(12,device=device,dtype=dtype).reshape(1,1,4,3).square()
        dependency=torch.autograd.grad((out.plan*weights).sum(),r,retain_graph=True)[0]
        actual_gradient=torch.autograd.grad((fast.plan*weights).sum(),r,retain_graph=True)[0]
        order=torch.tensor([2,0,3,1],device=device);permuted=dense[:,:,order][:,:,:,order]
        isomorphic=match(cost,a,b,valid,(permuted,permuted.square(),powers),beta,nu,checkpointed=False)
        proofs.append(dict(plan=comparison(fast.plan,out.plan),
            observed_gradient=comparison(actual_gradient[:,[0,3]],dependency[:,[0,3]],1e-7,1e-9),
            isomorphism=comparison(isomorphic.plan,fast.plan[:,:,order])))
        results.append((out.plan.detach(),float(dependency.abs().max())))
    contrast=float((results[0][0]-results[1][0]).abs().max())
    if contrast<1e-5 or min(v[1] for v in results)<=0:raise ValueError('Relations do not affect shared correspondence')
    # Uniform symmetric initialization may remain ambiguous; report, don't fail.
    symmetric=oracle.finite(cost,a,b,valid,torch.zeros(1,4,4,4,device=device,dtype=dtype),beta,nu)
    uniform_error=float((symmetric.plan-a[:,None,:,None]*b[:,:,None,:]).abs().max())
    return dict(path_star_plan_contrast=contrast,relation_gradient=[v[1] for v in results],symmetric_uniform_error=uniform_error,equal_unary=True,equal_edge_histogram=True,production=proofs)

def tiny_global():
    rows=[]
    valid=torch.ones(1,2,dtype=torch.bool)
    for tau,a0,b0,values in ((t,.4,.55,(.7,.2,.5,.8)) for t in (.05,.5,.95)):
        rows.append(_global_case(tau,a0,b0,values,valid))
    # A genuine nonconvex entropic objective with a symmetric stationary plan.
    rows.append(_global_case(.001,.5,.5,(1.,1.,1.,1.),valid))
    if rows[-1]['curvature_at_midpoint']>=0 or rows[-1]['stationary_gap']<=1e-6:
        raise ValueError('Nonconvex/symmetry limitation fixture did not execute')
    return rows

def _global_case(tau,a0,b0,values,valid):
    a=torch.tensor([[a0,1-a0]],dtype=torch.float64)
    r=torch.tensor([[[[0.,v],[v,0.]] for v in values]],dtype=torch.float64)
    beta=torch.full((1,4,2,2),.5,dtype=torch.float64);nu=torch.full_like(beta,1/3)
    beta[:,:,1,1]=tau;nu[:,:,1,1]=tau*tau
    def q(t):
        p=torch.tensor([[[[t,a0-t],[b0-t,1-a0-b0+t]]]],dtype=torch.float64)
        return float(oracle.quadratic(p,r,beta,nu,a,valid))
    interval=min(a0,b0);half=interval/2
    y0,y1,y2=q(0.),q(half),q(interval)
    quadratic=(y2-2*y1+y0)/(2*half*half);linear=(y1-y0-half*half*quadratic)/half
    coefficients=(quadratic,linear,y0)
    node=np.full((2,2),.5) if a0==b0==.5 else np.array([[.2,.5],[.4,.1]])
    result=oracle.continuous_2x2([a0,1-a0],[b0,1-b0],coefficients,node)
    if result['upper']-result['lower']>1e-9:raise ValueError('Uncertified continuous reference')
    # Verify interpolation away from the coefficient construction points.
    t=.137
    if abs(q(t)-(quadratic*t*t+linear*t+y0))>1e-12:raise ValueError('Tiny objective coefficient derivation failed')
    mid=half;p_mid=np.array([mid,a0-mid,b0-mid,1-a0-b0+mid])
    curvature=2*quadratic+.25*np.sum(1/p_mid)
    gap=None
    if a0==b0==.5:
        finite=oracle.finite(torch.tensor(node)[None,None],a,torch.tensor([[[b0,1-b0]]],dtype=torch.float64),valid,r,beta,nu)
        comparison(finite.plan,torch.full((1,1,2,2),.25,dtype=torch.float64))
        gap=q(.25)+.5-result['upper']
    return dict(coefficients=list(coefficients),tau=tau,curvature_at_midpoint=float(curvature),stationary_gap=gap,**result)

def longer_local():
    """Balanced tiny diagnostic with converged surrogates; no global claim."""
    a=np.array([.4,.6]);b=np.array([.55,.45]);p=a[:,None]*b
    valid=torch.ones(1,2,dtype=torch.bool);source=torch.tensor(a)[None]
    r=torch.tensor([[[[0.,v],[v,0.]] for v in (.7,.2,.5,.8)]],dtype=torch.float64)
    beta=torch.full((1,4,2,2),.5,dtype=torch.float64);nu=torch.full_like(beta,1/3)
    beta[:,:,1,1]=.2;nu[:,:,1,1]=.04
    cost=np.array([[.3,1.1],[.7,.2]]);h=1-np.square(a).sum()+1/16;rows=[]
    for i in range(32):
        old=p.copy();_,w,_=oracle.quadratic(torch.tensor(p)[None,None],r,beta,nu,source,valid,return_w=True)
        g=cost+2*w.sum(2)[0,0].numpy()/(4*h)
        p,surrogate,health=oracle.converged_surrogate(g,a,b,p)
        energy=float(oracle.quadratic(torch.tensor(p)[None,None],r,beta,nu,source,valid))
        objective=float((p*cost).sum()+energy+.25*(p*np.log(p/(a[:,None]*b))-p+a[:,None]*b).sum())
        rows.append(dict(outer=i+1,objective=objective,surrogate=surrogate,displacement=float(abs(p-old).sum()),**health))
    return dict(history=rows,global_optimum_claim=False,production_iterations_unchanged=True)

def derivative_checks():
    # Free logits preserve their simplex parameterizations in every perturbation.
    dtype=torch.float64;valid=torch.ones(1,2,dtype=torch.bool)
    x=direction(torch.arange(64,dtype=dtype).reshape(1,2,32)/32)
    f=torch.zeros(1,2,17,dtype=dtype);f[0,1,[11,13,15,16]]=torch.tensor([.3,-.2,.6,.7],dtype=dtype)
    relations=make_relation_operators(x,f,valid)
    def run(cost,al,bl,edge):
        a=.25+.5*(2*al.tanh()).softmax(-1)
        probability=(2*bl.tanh()).softmax(-1);b=.15+.7*probability
        tau=edge.sigmoid();beta=torch.nn.functional.pad(tau[...,None,None],(1,0,1,0),value=.5)
        nu=torch.nn.functional.pad(tau.square()[...,None,None],(1,0,1,0),value=1/3)
        result=match(cost,a,b,valid,relations,beta,nu,checkpointed=False)
        term=relation_terms(result.plan,relations,beta,nu,a,valid)
        p=result.plan;v=p.sum(-2)
        return objective(p,result.log_plan,cost,a,b,valid,term).sum()+(p.square().sum(-2)/v).sum()
    args=(torch.tensor([[[[.5,.9],[1.2,.3]]]],dtype=dtype,requires_grad=True),
          torch.tensor([[.2,-.1]],dtype=dtype,requires_grad=True),
          torch.tensor([[[.1,-.2]]],dtype=dtype,requires_grad=True),
          torch.tensor([[.2,-.3,.4,-.1]],dtype=dtype,requires_grad=True))
    gradcheck=torch.autograd.gradcheck(run,args,eps=1e-6,rtol=1e-3,atol=1e-5,fast_mode=True)
    gradient=torch.autograd.grad(run(*args),args)
    directions=[torch.sin(torch.arange(t.numel(),dtype=dtype)+.3).reshape_as(t)/max(1,t.numel()) for t in args]
    analytic=float(sum((g*d).sum() for g,d in zip(gradient,directions)).detach());rows=[]
    for step in (1e-4,1e-5,1e-6):
        estimate=float(((run(*(a+step*d for a,d in zip(args,directions)))-run(*(a-step*d for a,d in zip(args,directions))))/(2*step)).detach())
        error=abs(estimate-analytic)
        if error>1e-5+1e-3*abs(analytic):raise ValueError('Finite program directional derivative failed')
        rows.append(dict(step=step,analytic=analytic,estimate=estimate,error=error))
    return dict(gradcheck=bool(gradcheck),directional=rows)

def view_checks(device):
    from .head import RelationalTemplateHead
    from .fixtures import core
    torch.manual_seed(617);head=RelationalTemplateHead(checkpointed=False).to(device=device,dtype=torch.float64)
    with torch.no_grad():
        for m in (head.source_score,head.delta_score,head.background_score):m.weight.normal_(std=.1);m.bias.normal_(std=.1)
        head.target_logits.normal_(std=.2)
    h,z,f,v=[t.to(device) for t in core(2,7)];h.requires_grad_();z.requires_grad_()
    actual=head.make_views_masses(h,z,v);reference=oracle.views(h,z,v,dict(head.named_parameters()))
    labels=('x','atoms','source','target','proportions','delta','cost','context','probability')
    values={n:comparison(a,b) for n,a,b in zip(labels,actual,reference)}
    # Deterministic nonconstant projections exercise normalization and every
    # learned mass direction, without perturbing a normalized mass coordinate.
    weights=[torch.sin(torch.arange(a.numel(),device=device,dtype=torch.float64)+.3).reshape_as(a) for a in actual]
    inputs={n:p for n,p in head.named_parameters() if not n.startswith(('edge_logits','atom_hidden.','atom_out.','score_hidden.','output.'))}
    inputs.update(hidden=h,native_context=z)
    a_loss=sum((a*w).sum() for a,w in zip(actual,weights));b_loss=sum((b*w).sum() for b,w in zip(reference,weights))
    ga=torch.autograd.grad(a_loss,tuple(inputs.values()),retain_graph=True);gb=torch.autograd.grad(b_loss,tuple(inputs.values()))
    return dict(values=values,gradients={n:comparison(a,b,1e-7,1e-9) for n,a,b in zip(inputs,ga,gb)})

def cancellation_checks(device=None):
    device=torch.device('cpu') if device is None else device
    rows=[];dtype=torch.float64
    for rho in (1-1e-12,1e-12):
        x=torch.zeros(1,2,32,device=device,dtype=dtype);x[0,0,0]=1
        x[0,1,0]=1-2*rho;x[0,1,1]=math.sqrt(1-(1-2*rho)**2)
        f=torch.zeros(1,2,17,device=device,dtype=dtype)
        f[0,:,11]=torch.tensor([-math.sqrt(rho),math.sqrt(rho)],device=device,dtype=dtype);f[0,:,13]=f[0,:,11]
        f[0,:,15]=torch.tensor([0.,math.sqrt(.16*rho/(1-rho))],device=device,dtype=dtype)
        valid=torch.ones(1,2,device=device,dtype=torch.bool);a=torch.full((1,2),.5,device=device,dtype=dtype)
        p=torch.tensor([[[[.05,.45],[.05,.45]]]],device=device,dtype=dtype,requires_grad=True)
        beta=torch.full((1,4,2,2),.5,device=device,dtype=dtype);nu=torch.full_like(beta,1/3)
        beta[:,:,1,1]=rho;nu[:,:,1,1]=rho*rho
        operators=make_relation_operators(x,f,valid);r=oracle.dense_relations(x,f,valid)
        actual=relation_terms(p,operators,beta,nu,a,valid)
        reference=oracle.quadratic(p,r,beta,nu,a,valid)
        g1=torch.autograd.grad(actual.energy.sum(),p,retain_graph=True)[0];g2=torch.autograd.grad(reference.sum(),p)[0]
        # Raw rounded operands and all four expanded terms are retained. The
        # absolute error budget remains 1e-10 even when a result is near zero.
        u=p.detach().sum(-1);v=p.detach().sum(-2);terms=[]
        for c in range(4):
            rr=r[:,c];be=beta[:,c];nn=nu[:,c]
            terms.extend([float((u[:,0,None,:]@rr.square()@u[:,0,:,None]).sum()),
                float(-2*(p.detach()*(rr[:,None]@p.detach()@be)).sum()),
                float((v[...,None,:]@nn@v[...,:,None]).sum()),float(-(p.detach()*(p.detach()@nn)).sum())])
        h=float(a.sum(-1).square()-a.square().sum(-1)+1/16)
        error=float((actual.energy-reference).detach().abs().max())
        if error>1e-10:raise ValueError('Absolute expanded-contraction cancellation bound')
        rows.append(dict(p=p.detach()[0,0].tolist(),a=a[0].tolist(),relations=r[0].tolist(),beta=beta[0].tolist(),nu=nu[0].tolist(),
            actual=float(actual.energy.detach()),reference=float(reference.detach()),maximum_error=error,
            absolute_summand_scale=math.fsum(abs(t) for t in terms)/(4*h),gradient=comparison(g1,g2,1e-7,1e-9)))
    return rows

def math_checks(device=None,*,small=False):
    device=torch.device('cpu') if device is None else device
    # Global/primal references deliberately run on CPU, independent of CUDA.
    return dict(passed=True,execution=device.type,version='relational_math_v1',algebra=[algebra_case(n,device) for n in ((1,2,7) if small else (1,2,7,8,17,65,97,128))],
        finite=[finite_case(n,dtype=dtype,device=device) for dtype in (torch.float64,torch.float32) for n in (2,7)],
        surrogate=surrogate_checks(),global_2x2=tiny_global(),local_diagnostic=longer_local(),mechanism=mechanism_checks(device),derivatives=derivative_checks(),views=view_checks(device),cancellation=cancellation_checks(device))
