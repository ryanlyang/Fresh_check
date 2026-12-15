"""Exact weighted-root forest identities via one FP64 Cholesky/identity solve."""
import torch
from .observations import typed
from .readout import summaries

HEALTH_FIELDS=('residual','skew_t','skew_k','row_error','conservation','probability_min','probability_max',
               'entropy','variance','distinct','mean','effective','moment_excess')


def infer(w,q,valid,v,f,*,primary=False,alpha=None,components=None,identity=None,joint_indices=None,joint_weights=None):
    if (w.dtype!=torch.float64 or q.dtype!=torch.float64 or valid.dtype!=torch.bool or valid.ndim!=2
            or w.shape!=valid.shape+(valid.shape[1],) or q.shape!=valid.shape
            or v.shape!=valid.shape+(32,) or f.shape!=valid.shape+(16,)
            or not bool(valid.any(-1).all())):raise ValueError('FP64 aligned nonempty forest primitive required')
    pair=valid[:,:,None]&valid[:,None,:];off=~torch.eye(valid.shape[1],device=w.device,dtype=torch.bool)[None]
    w=torch.where(pair,w,0.);q=torch.where(valid,q,1.)
    if (not bool(torch.isfinite(w).all()) or not bool(torch.isfinite(q).all())
            or bool((w<0).any()) or not bool((q>0).all()) or bool(w.diagonal(dim1=-2,dim2=-1).any())):
        raise FloatingPointError('Invalid forest weights or roots')
    if primary and (not bool(torch.where(valid[...,None],v,0.).abs().le(1).all())
                    or not bool(torch.where(valid[...,None],f,0.).abs().le(1).all())):
        raise FloatingPointError('Primary forest value/features exceed tanh bounds')
    norm=lambda x:x.abs().sum(-1).amax(-1)
    wn=norm(w);denominator=torch.where(wn>0,wn,torch.ones_like(wn))
    skew_w=norm(w-w.transpose(-1,-2))/denominator
    if bool((skew_w>1e-12).any()):raise FloatingPointError('Asymmetric forest affinity')
    w=(w+w.transpose(-1,-2))/2
    lap=torch.diag_embed(w.sum(-1))-w;sqrtq=q.sqrt()
    eye=(torch.eye(valid.shape[1],device=w.device,dtype=torch.float64) if identity is None else identity).expand_as(w)
    raw_t=eye+lap/sqrtq[:,:,None]/sqrtq[:,None,:]
    skew_t=norm(raw_t-raw_t.transpose(-1,-2))/norm(raw_t).clamp_min(1)
    t=typed('matrix',(raw_t+raw_t.transpose(-1,-2))/2)
    with torch.profiler.record_function('forest.factor'):
        chol,info=torch.linalg.cholesky_ex(t)
    if bool(info.any()) or not bool(torch.isfinite(chol).all()) or not bool((chol.diagonal(dim1=-2,dim2=-1)>0).all()):
        raise FloatingPointError('Forest Cholesky failed; no repair or fallback')
    typed('factor',chol)
    logdet_t=2*chol.diagonal(dim1=-2,dim2=-1).log().sum(-1)
    with torch.profiler.record_function('forest.solve'):raw_k=torch.cholesky_solve(eye,chol)
    skew_k=norm(raw_k-raw_k.transpose(-1,-2))/norm(raw_k).clamp_min(1)
    solved=(raw_k+raw_k.transpose(-1,-2))/2
    k=typed('kernel',torch.where(pair,solved,0.));p=k.diagonal(dim1=-2,dim2=-1)
    gdiag=p/q
    e=torch.where(pair&off,w*(gdiag[:,:,None]+gdiag[:,None,:]-2*k/sqrtq[:,:,None]/sqrtq[:,None,:]),0.)
    u=torch.where(pair,k/sqrtq[:,:,None]*sqrtq[:,None,:],0.)
    typed('edge',e);typed('assignment',u)
    with torch.profiler.record_function('forest.joint'):
        result=summaries(p,e,k,u,logdet_t,q,w,v,f,valid,joint_indices=joint_indices,joint_weights=joint_weights)
    with torch.no_grad(),torch.profiler.record_function('forest.health'):
        residual=norm(t@solved-eye)/(norm(t)*norm(solved)+1)
        n=valid.sum(-1).double();slack=1e-10*n;conservation=(e.sum((-1,-2))/2+p.sum(-1)-n).abs()
        row_error=torch.where(valid,(u.sum(-1)-1).abs(),0.).amax(-1)
        h=result['entropy'];m=result['m'];var=result['variance'];d=result['distinct'];joint=result['joint']
        if components is None:c=torch.ones_like(n)
        else:c=torch.as_tensor(components,device=n.device,dtype=torch.float64).expand_as(n)
        values=(w,q,t,chol,k,p,e,u,*result.values())
        if not all(bool(torch.isfinite(x).all()) for x in values):raise FloatingPointError('Nonfinite forest result')
        probability_min=torch.stack([x.amin(tuple(range(1,x.ndim))) for x in (p,e,u,joint)]).amin(0)
        probability_max=torch.stack([x.amax(tuple(range(1,x.ndim))) for x in (p,e,u,joint)]).amax(0)
        moment_bound=(result['moment'].abs().amax((-1,-2))-d/(d+1))
        expected_joint=torch.where(pair&off,p[:,:,None]*p[:,None,:]-k.square(),0.)
        edge_ids=torch.triu_indices(valid.shape[1],valid.shape[1],1,device=w.device)
        edge_w=torch.where(w[:,edge_ids[0],edge_ids[1]]>0,w[:,edge_ids[0],edge_ids[1]],1.)
        expected_entropy=logdet_t+((1-p)*torch.where(valid,q.log(),0.)).sum(-1)-(e[:,edge_ids[0],edge_ids[1]]*edge_w.log()).sum(-1)
        if (not bool(torch.equal(joint,expected_joint)) or not bool(torch.equal(h,expected_entropy))
                or bool((joint.sum((-1,-2))-d).abs().gt(1e-9*n).any())):
            raise FloatingPointError('Forest dependence/entropy consistency failed')
        healthy=((residual<=1e-10)&(skew_t<=1e-12)&(skew_k<=1e-12)&(row_error<=1e-10)
            &(probability_min>=-1e-10)&(probability_max<=1+1e-10)&(conservation<=1e-9*n)
            &(h>=-slack)&(h<=result['hmax']+slack)&(var>=-slack)&(var<=(n-c)/4+slack)
            &(d>=-slack)&(m>=c-slack)&(m<=n+slack)&(result['effective']>=1-slack)
            &(result['effective']<=n+slack)&(moment_bound<=slack))
        if bool((k[~pair]!=0).any()) or bool((p[~valid]!=0).any()) or bool((result['nodes'][~valid]!=0).any()):
            raise FloatingPointError('Dummy nodes contributed forest evidence')
        if primary:
            if alpha is None:raise ValueError('Primary health needs alpha')
            qmean=(torch.where(valid,q,0.).sum(-1)/n-1).abs()
            if (bool((qmean>1e-12).any()) or bool(((q[valid]<1/3-1e-12)|(q[valid]>3+1e-12)).any())
                    or bool(((alpha<.125-1e-12)|(alpha>256+1e-12)).any())
                    or not bool((w[pair&off]>0).all()) or bool((w.sum(-1)>alpha[:,None]+1e-12).any())):
                raise FloatingPointError('Primary graph gauge/support/bounds invalid')
        if not bool(healthy.all()):raise FloatingPointError('Forest numerical health failed before backward')
        health=dict(residual=residual.detach(),skew_t=skew_t.detach(),skew_k=skew_k.detach(),
            row_error=row_error.detach(),conservation=conservation.detach(),probability_min=probability_min.detach(),
            probability_max=probability_max.detach(),entropy=h.detach(),variance=var.detach(),distinct=d.detach(),
            mean=m.detach(),effective=result['effective'].detach(),moment_excess=moment_bound.detach())
    result.update(p=p,e=e,k=k,u=u,log_partition=logdet_t+torch.where(valid,q.log(),0.).sum(-1),health=health)
    return result
