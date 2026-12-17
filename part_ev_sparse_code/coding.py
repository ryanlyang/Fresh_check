"""Two finite nonnegative revisions with a single differentiable dictionary."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .precision import scope
from .config import TURN_ON_WIDTH

def work_dtype(x):return torch.float64 if x.dtype==torch.float64 else torch.float32

def turn_on(t):
    """C1 positive part. Bound the polynomial input even in the unused branch."""
    q=t.clamp(0.,TURN_ON_WIDTH)
    u=q*(1./TURN_ON_WIDTH)
    return torch.where(t>=TURN_ON_WIDTH,t,q*u*(2.-u))

def finite_code(x,d,threshold,steps,*,mode='full'):
    """Finite generic dictionary program; frozen model supplies512 atoms/d128."""
    with scope('code.analysis'),torch.profiler.record_function('code.analysis'):analysis=F.linear(x,d)
    with torch.autocast(x.device.type,enabled=False),scope('code.revision'):
        a=analysis.to(work_dtype(x));t1=steps[0]*(a-threshold);c1=turn_on(t1)
    reconstruction=feedback=t2=None
    if mode=='full':
        with scope('code.reconstruction'),torch.profiler.record_function('code.reconstruction'):reconstruction=F.linear(c1,d.T)
        with torch.autocast(x.device.type,enabled=False),scope('code.revision'):residual=x-reconstruction.to(work_dtype(x))
        with scope('code.feedback'),torch.profiler.record_function('code.feedback'):feedback=F.linear(residual,d)
        with torch.autocast(x.device.type,enabled=False),scope('code.revision'):
            t2=c1+steps[1]*(feedback.to(work_dtype(x))-threshold);c2=turn_on(t2)
    elif mode=='diagonal':
        with torch.autocast(x.device.type,enabled=False),scope('code.revision'):
            feedback=a-d.square().sum(-1)*c1;t2=c1+steps[1]*(feedback-threshold);c2=turn_on(t2)
    elif mode=='one_step':c2=c1
    else:raise ValueError('Unknown finite-code mode')
    return c2,dict(a=a,t1=t1,c1=c1,reconstruction=reconstruction,feedback=feedback,t2=t2,c2=c2,analysis_dtype=analysis.dtype)

class CompetitiveCode(nn.Module):
    def __init__(self,weight,*,mode='full'):
        super().__init__()
        if weight.shape!=(512,128) or mode not in ('full','diagonal','one_step'):raise ValueError('Frozen dictionary/mode')
        self.raw_dictionary=nn.Parameter(weight.detach().clone())
        rho=math.log(math.expm1(.1-1e-4))
        self.threshold_raw=nn.Parameter(torch.full((512,),rho,dtype=torch.float64).to(weight.dtype))
        self.step_raw=nn.Parameter(torch.zeros(1 if mode=='one_step' else 2,dtype=weight.dtype))
        self.mode=mode

    def forward(self,u,valid,*,details=False):
        if u.ndim!=3 or u.shape[-1]!=128 or valid.shape!=u.shape[:2][::-1] or valid.dtype!=torch.bool:raise ValueError('Coding shape/binary mask')
        m=valid.T[...,None]
        with torch.autocast(u.device.type,enabled=False),scope('code.transforms'):
            x=torch.where(m,u.to(work_dtype(u)),0)
            if not bool(torch.isfinite(x).all()):raise FloatingPointError('Nonfinite valid coding input')
            w=self.raw_dictionary.to(work_dtype(u))
            d=w/(w.square().sum(-1,keepdim=True)+1e-6).sqrt()
            threshold=1e-4+torch.logaddexp(self.threshold_raw.to(work_dtype(u)),w.new_zeros(()))
            steps=.2*self.step_raw.to(work_dtype(u)).sigmoid()
        c2,raw=finite_code(x,d,threshold,steps,mode=self.mode)
        with torch.autocast(u.device.type,enabled=False):
            c2=torch.where(m,c2,0);out=c2.to(raw.pop('analysis_dtype'))
            if not bool(torch.isfinite(out).all()):raise FloatingPointError('Nonfinite competitive code or boundary cast')
        if not details:return out
        return out,dict(raw,x=x,d=d,threshold=threshold,steps=steps,c2=c2,returned=out)
