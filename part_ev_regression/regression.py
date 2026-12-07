"""Condition-bounded weighted ridge and exact fixed-design row deletion."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .config import SCIENCE, POLICY
from .observations import typed, record

HEALTH_NAMES = ('nonempty','inputs_finite','keys_bounded','values_bounded','weights_bounded',
    'ridge_bounded','gram_trace','cholesky_status','solution_finite','solve_residual',
    'reconstruction_residual','leverage_bound','prediction_bound','fusion_finite')
STAT_NAMES = ('lambda','weight_min_times_count','weight_max_times_count','leverage_min',
    'leverage_max','denominator_min','prediction_energy','innovation_energy',
    'correction_rms','source_rms')

def sensitive_dtype(tensor):
    return torch.float64 if tensor.dtype==torch.float64 else torch.float32

def normalize(tensor):
    with torch.autocast(tensor.device.type,enabled=False):
        value=tensor.to(sensitive_dtype(tensor))
        return F.layer_norm(value,(value.shape[-1],),eps=1e-5)

def fit_projected(keys,values,scores,valid,ridge):
    """One factorization per jet. Public pure helper also used by independent tests.

    Shapes: keys [B,N,16], values [B,N,32], scores/valid [B,N].
    Small test dimensions are permitted here; the learned stage fixes 16/32.
    Failed factors use a diagnostic-only safe solve and a false health flag;
    no failed output can become healthy candidate logits or reach an optimizer.
    """
    if (keys.ndim!=3 or values.ndim!=3 or scores.shape!=keys.shape[:2]
            or valid.shape!=scores.shape or values.shape[:2]!=scores.shape
            or valid.dtype!=torch.bool or not 1<=keys.shape[1]<=128):
        raise ValueError('Malformed projected regression rows/mask')
    with torch.autocast(keys.device.type,enabled=False),torch.profiler.record_function('regression.fit'):
        dtype=sensitive_dtype(keys);m=valid;batch,length,width=keys.shape
        k=torch.where(m[...,None],keys.to(dtype),0)
        y=torch.where(m[...,None],values.to(dtype),0)
        s=torch.where(m,scores.to(dtype),0)
        n=m.sum(-1,keepdim=True);count=n.clamp_min(1).to(dtype)
        lam=torch.as_tensor(ridge,device=k.device,dtype=dtype)
        if lam.ndim==0: lam=lam.expand(batch)
        if lam.shape!=(batch,): raise ValueError('Scalar or per-jet ridge required')
        unmasked=(1+.5*s.tanh())/count
        # sqrt is taken BEFORE masking; its argument is strictly positive.
        root=torch.where(m,unmasked.sqrt(),0);w=root.square()
        x=torch.cat((m[...,None].to(dtype),k),-1)
        with torch.profiler.record_function('regression.statistics'):
            t=root[...,None]*x;u=root[...,None]*y
            eye=torch.eye(width+1,device=k.device,dtype=dtype)
            a=typed('gram',t.transpose(-1,-2)@t+lam[:,None,None]*eye)
            c=t.transpose(-1,-2)@u
        with torch.profiler.record_function('regression.cholesky_solve'):
            l,info=torch.linalg.cholesky_ex(a,check_errors=False)
            typed('cholesky',l)
            rhs=typed('rhs',torch.cat((c,t.transpose(-1,-2)),-1))
            # Failed status is always fatal to training, not a valid fallback.
            safe_l=torch.where((info==0)[:,None,None],l,eye)
            solved=typed('solve',torch.cholesky_solve(rhs,safe_l))
        theta=solved[...,:y.shape[-1]];z=solved[...,y.shape[-1]:]
        with torch.profiler.record_function('regression.deleted_predictions'):
            fitted=x@theta
            h=(t*z.transpose(-1,-2)).sum(-1);den=1-h
            # A bad denominator remains an error, never an epsilon-altered fit.
            safe_den=torch.where(den>0,den,torch.ones_like(den))
            innovation=torch.where(m[...,None],(y-fitted)/safe_den[...,None],0)
            prediction=torch.where(m[...,None],y-innovation,0)
        typed('prediction',prediction);typed('innovation',innovation)
        norm=lambda q:torch.linalg.vector_norm(q,dim=(-2,-1))
        solve_res=norm(a@theta-c)/(norm(a)*norm(theta)+norm(c)+1e-12)
        reconstruction=norm(l@l.transpose(-1,-2)-a)/(norm(l).square()+norm(a)+1e-12)
        key_norm=k.square().sum(-1);x_norm=x.square().sum(-1)
        bound=lam[:,None]/(lam[:,None]+w*x_norm)
        slack=POLICY['bound_slack'];trace=t.square().sum((-2,-1))
        masked_all=lambda condition: (condition|~m).all(-1)
        flags=torch.stack((n[:,0]>0,
            masked_all(torch.isfinite(keys).all(-1)&torch.isfinite(values).all(-1)&torch.isfinite(scores)),
            masked_all(key_norm<=1+slack),masked_all(y.square().sum(-1)<=y.shape[-1]+slack),
            masked_all((w*count>=.5-slack)&(w*count<=1.5+slack)),
            torch.isfinite(lam)&(lam>=.05-slack)&(lam<=.5+slack),trace<=3+slack,info==0,
            torch.isfinite(solved).all((-2,-1)),solve_res<=POLICY['solve_residual'],
            reconstruction<=POLICY['solve_residual'],
            masked_all(torch.isfinite(den)&(den>0)&(den>=bound-slack)&(h>=-slack)),
            masked_all(prediction.square().sum(-1).sqrt()<=torch.sqrt(24/lam[:,None])+slack)),dim=-1)
        return dict(keys=k,values=y,weights=w,design=x,weighted_design=t,weighted_values=u,
            gram=a,cross=c,cholesky=l,theta=theta,fitted=fitted,leverage=h,denominator=den,
            prediction=prediction,innovation=innovation,count=n,ridge=lam,flags=flags,
            solve_residual=solve_res,reconstruction_residual=reconstruction)

class RegressionStage(nn.Module):
    """Pure stage: no cross-jet state, fitted parameter cache or running norm."""
    def __init__(self,name='stage',checkpointed=True):
        super().__init__();self.name=name;self.checkpointed=checkpointed
        self.rho=nn.Parameter(torch.tensor(-math.log(8.)))
        self.key_hidden=nn.Linear(128,64);self.key_out=nn.Linear(64,16)
        self.value_hidden=nn.Linear(128,64);self.value_out=nn.Linear(64,32)
        self.weight_score=nn.Linear(128,1)
        self.fusion=nn.Linear(100,128);self.output=nn.Linear(128,128,bias=False)
        for layer in self.modules():
            if isinstance(layer,nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None: nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.weight_score.weight);nn.init.zeros_(self.weight_score.bias)
        nn.init.zeros_(self.output.weight)

    def details(self,hidden,valid):
        if hidden.ndim!=3 or hidden.shape[-1]!=128 or valid.shape!=hidden.shape[:2][::-1]:
            raise ValueError('Expected sequence-first hidden and [B,N] mask')
        with torch.profiler.record_function('regression.views'):
            clean=torch.where(valid[...,None],hidden.transpose(0,1),0)
            u=normalize(clean);typed('norm',u)
            raw_k=self.key_out(F.gelu(self.key_hidden(u)))
            raw_y=self.value_out(F.gelu(self.value_hidden(u)))
            raw_s=self.weight_score(u).squeeze(-1)
            with torch.autocast(hidden.device.type,enabled=False):
                dtype=sensitive_dtype(hidden)
                k=raw_k.to(dtype).tanh()/4
                y=normalize(raw_y)
                lam=.05+.45*self.rho.to(dtype).sigmoid();typed('ridge',lam)
                fit=fit_projected(k,y,raw_s,valid,lam)
                p,e,h=fit['prediction'],fit['innovation'],fit['leverage']
                n=fit['count'].to(dtype);support=(n-1)/(n+3)
                count_feature=torch.log(n)/math.log(128)
                phi=typed('fusion_features',torch.cat((p,e,p*e,h[...,None],
                    count_feature[:,None].expand(-1,hidden.shape[0],-1),
                    e.square().mean(-1,keepdim=True).log1p(),
                    p.square().mean(-1,keepdim=True).log1p()),-1))
        with torch.profiler.record_function('regression.fusion'):
            fused=F.gelu(self.fusion(phi))
            with torch.autocast(hidden.device.type,enabled=False):
                delta=typed('correction',self.output(fused.to(dtype))*support[:,None])
                delta=torch.where(valid[...,None],delta,0)
                flags=torch.cat((fit['flags'],torch.isfinite(delta).all((-2,-1))[:,None]),-1)
                # Count==0 is invalid but still produces a bounded diagnostic.
                denom=n.clamp_min(1);masked=lambda a:torch.where(valid,a,0).sum(-1)/denom[:,0]
                with torch.no_grad():
                    statistics=torch.stack((fit['ridge'],
                        (fit['weights']*n).masked_fill(~valid,float('inf')).amin(-1),
                        (fit['weights']*n).amax(-1),h.masked_fill(~valid,float('inf')).amin(-1),
                        h.amax(-1),fit['denominator'].masked_fill(~valid,float('inf')).amin(-1),
                        masked(p.square().mean(-1)),masked(e.square().mean(-1)),
                        masked(delta.square().mean(-1)).sqrt(),masked(clean.to(dtype).square().mean(-1)).sqrt()),-1)
        updated=hidden+delta.transpose(0,1).to(hidden.dtype)
        fit.update(delta=delta,phi=phi,updated=updated,health=flags,statistics=statistics)
        return fit

    def compute(self,hidden,valid):
        fit=self.details(hidden,valid)
        return fit['updated'],fit['health'],fit['statistics']

    def forward(self,hidden,valid):
        args=(hidden,valid)
        if self.checkpointed and self.training and torch.is_grad_enabled():
            out,flags,stats=checkpoint(self.compute,*args,use_reentrant=False,preserve_rng_state=True)
        else: out,flags,stats=self.compute(*args)
        record(self.name,flags,stats)
        return out,flags
