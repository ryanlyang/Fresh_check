"""Twelve finite old-state Newton–Schulz steps, checkpointed in four segments."""
import math
import torch
from torch.utils.checkpoint import checkpoint
from .config import SCIENCE as C,POLICY
from .moments import finite
from .observations import typed


def sym(a):return (a+a.transpose(-1,-2))*.5


def root(s,*,checkpointed=True,identity=None,history=False):
    if s.ndim!=3 or s.shape[-2:]!=(32,32) or s.dtype!=torch.float64:
        raise ValueError('The covariance matrix program requires B,32,32 FP64')
    i=torch.eye(32,device=s.device,dtype=torch.float64) if identity is None else identity
    if i.shape!=(32,32) or i.dtype!=torch.float64 or not torch.equal(i,torch.eye(32,device=s.device,dtype=torch.float64)):
        raise ValueError('Fixed Newton–Schulz identity changed')
    finite(s,'regularized matrix');t=s.diagonal(dim1=-2,dim2=-1).sum(-1)
    if bool((t<=0).any()):raise FloatingPointError('Nonpositive regularized trace')
    a=s/t[:,None,None];y=a;z=i.expand_as(s);stages=[];flags=[]
    for start in range(0,12,3):
        def segment(yy,zz,ii,*,start=start):
            with torch.profiler.record_function('covariance.root_segment_'+str(start//3)):
                status=[]
                for _ in range(3):
                    transform=.5*(3*ii-zz@yy)
                    next_y=sym(yy@transform);next_z=sym(transform@zz)
                    status.append(torch.isfinite(next_y).all()&torch.isfinite(next_z).all())
                    yy,zz=next_y,next_z
                return yy,zz,torch.stack(status)
        if history:
            # Diagnostic-only stage capture; production retains segment boundaries only.
            for k in range(3):
                transform=.5*(3*i-z@y)
                y,z=sym(y@transform),sym(transform@z)
                stages.append((y,z))
            flags.append(torch.stack([torch.isfinite(v).all() for pair in stages[-3:] for v in pair]))
        elif checkpointed and torch.is_grad_enabled():
            y,z,status=checkpoint(segment,y,z,i,use_reentrant=False,preserve_rng_state=True);flags.append(status)
        else:y,z,status=segment(y,z,i);flags.append(status)
    if not bool(torch.cat(flags).all()):raise FloatingPointError('Nonfinite Newton–Schulz iterate')
    result=t.sqrt()[:,None,None]*y;finite(result,'scale-compensated root')
    # Health products/factorizations are not the root computation or its backward.
    with torch.profiler.record_function('covariance.matrix_health'),torch.no_grad():
        root_residual=torch.linalg.matrix_norm(result@result-s)/torch.linalg.matrix_norm(s)
        coupled_residual=torch.linalg.matrix_norm(i-z@y)/math.sqrt(32)
        s_info=torch.linalg.cholesky_ex(s.detach(),check_errors=False)[1]
        r_info=torch.linalg.cholesky_ex(result.detach(),check_errors=False)[1]
        if (bool((s_info!=0).any()) or bool((r_info!=0).any())
                or bool((root_residual>POLICY['root_residual']).any())
                or bool((coupled_residual>POLICY['coupled_residual']).any())
                or not bool(torch.isfinite(root_residual).all()&torch.isfinite(coupled_residual).all())):
            raise FloatingPointError('Covariance root/coupled residual or detached Cholesky health failure: '
                f'root={float(root_residual.max())}@batch={int(root_residual.argmax())}, '
                f'coupled={float(coupled_residual.max())}@batch={int(coupled_residual.argmax())}, '
                f'S_cholesky={(s_info!=0).nonzero().flatten()[:4].cpu().tolist()}, '
                f'R_cholesky={(r_info!=0).nonzero().flatten()[:4].cpu().tolist()}')
    typed('matrix',result);typed('iterations',y)
    return dict(root=result,ns_inverse_iterate=z,normalized=a,trace_regularized=t,
                root_residual=root_residual,coupled_residual=coupled_residual,stages=stages)


def shrink_root(covariance,neff,*,checkpointed=True,identity=None,diagonal=False):
    with torch.profiler.record_function('covariance.shrink_normalize'):
        i=torch.eye(32,device=covariance.device,dtype=torch.float64) if identity is None else identity
        trace=covariance.diagonal(dim1=-2,dim2=-1).sum(-1)
        alpha=.05+.45*32/(32+neff-1)
        used=torch.diag_embed(covariance.diagonal(dim1=-2,dim2=-1)) if diagonal else covariance
        s=(1-alpha[:,None,None])*used+(alpha*trace/32+C['absolute_floor'])[:,None,None]*i
        finite(s,'shrinkage');finite(alpha,'support-dependent shrinkage')
        if bool(((alpha<(.05+.45*32/159)-1e-10)|(alpha>.5+1e-10)).any()):
            raise FloatingPointError('Support-dependent shrinkage outside declared spectral regime')
    result=root(s,checkpointed=checkpointed,identity=i)
    return dict(result,regularized=s,alpha=alpha,used_covariance=used)
