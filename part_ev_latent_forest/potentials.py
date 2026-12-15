"""One bounded, class-independent graph from aligned native observations."""
import torch
from .observations import typed


def graph(affinity,root_score,alpha_score,theta,features,valid,*,diagonal=None):
    if (valid.dtype!=torch.bool or valid.ndim!=2 or not bool(valid.any(-1).all())
            or affinity.shape!=valid.shape+(16,) or root_score.shape!=valid.shape
            or alpha_score.shape!=valid.shape[:1] or theta.shape!=(3,)
            or features.shape!=valid.shape+(4,)):
        raise ValueError('Aligned nonempty forest graph inputs required')
    clean=lambda x:torch.where(valid[...,None],x,0.).double()
    a=clean(affinity);x=clean(features);root_raw=torch.where(valid,root_score,0.).double()
    if not all(bool(torch.isfinite(z).all()) for z in (a,x,root_raw,alpha_score,theta)):
        raise FloatingPointError('Nonfinite forest potentials')
    if not bool(x[...,2:].abs().le(1+2e-5).all()):raise FloatingPointError('Invalid processed tracking contrast')
    # Attached rescaling evaluates a/sqrt(||a||^2+0.1^2), including a=0.
    scale=a.abs().amax(-1,keepdim=True).clamp_min(.1)
    direction=(a/scale)/((a/scale).square().sum(-1,keepdim=True)+(.1/scale).square()).sqrt()
    r=.5+root_raw.sigmoid()
    if not bool(torch.isfinite(r).all()):raise FloatingPointError('Nonfinite forest root score')
    n=valid.sum(-1).double();mean=(r*valid).sum(-1)/n
    q=torch.where(valid,r/mean[:,None],1.)
    alpha=torch.pow(2.,-3+11*alpha_score.double().sigmoid())
    beta=4*theta.double().sigmoid();rows=[]
    for start in range(0,valid.shape[1],32):
        stop=min(start+32,valid.shape[1]);left=x[:,start:stop]
        angle=(left[...,0,None]-x[:,None,:,0]).square()+4*torch.sin((left[...,1,None]-x[:,None,:,1])/2).square()
        angular=angle/(.16+angle)
        tracking=(left[...,2:,None]-x[:,:,2:].transpose(1,2)[:,None]).square()/4
        penalty=beta[0]*angular+(tracking*beta[1:][None,None,:,None]).sum(-2)
        dot=direction[:,start:stop]@direction.transpose(-1,-2)
        score=8*torch.tanh(dot-penalty)
        edge=1e-4+(1-1e-4)*score.sigmoid()
        rows.append(alpha[:,None,None]*edge/(n-1).clamp_min(1)[:,None,None])
    w=torch.cat(rows,1);pair=valid[:,:,None]&valid[:,None,:]
    if diagonal is None:diagonal=torch.eye(valid.shape[1],device=valid.device,dtype=torch.bool)
    pair=pair&~diagonal[None]
    w=torch.where(pair,(w+w.transpose(-1,-2))/2,0.)
    typed('directions',direction);typed('geometry',x);typed('weights',w);typed('roots',q);typed('alpha',alpha)
    return w,q,alpha
