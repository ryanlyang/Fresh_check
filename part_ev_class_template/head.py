"""Joint constituent allocation to eight class atoms and bounded background."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from .config import SCIENCE
from .matching import direction,match,independent_reference,summarize
from .observations import typed,record


class TemplateHead(nn.Module):
    def __init__(self,*,seed=101,checkpointed=True):
        super().__init__()
        self.checkpointed=checkpointed
        self.norm=nn.LayerNorm(128,eps=1e-5)
        self.particle_hidden=nn.Linear(128,64)
        self.particle_out=nn.Linear(64,32)
        self.source_score=nn.Linear(32,1)
        self.background_score=nn.Linear(32,1)
        self.delta_score=nn.Linear(32,1)
        self.context=nn.Linear(128,32)
        self.atoms=nn.Parameter(torch.empty(10,8,32))
        self.target_logits=nn.Parameter(torch.zeros(10,8))
        self.atom_hidden=nn.Linear(36,64)
        self.atom_out=nn.Linear(64,32)
        self.score_hidden=nn.Linear(102,64)
        self.output=nn.Linear(64,1,bias=False)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:nn.init.zeros_(module.bias)
        for module in (self.source_score,self.background_score,self.delta_score,self.output):
            nn.init.zeros_(module.weight)
            if module.bias is not None:nn.init.zeros_(module.bias)
        banks=[]
        for c in range(10):
            key=int.from_bytes(hashlib.sha256(f'{seed}:class-template-atoms-v1:{c}'.encode()).digest()[:8],'little')%(2**63-1)
            generator=torch.Generator(device='cpu').manual_seed(key)
            q,r=torch.linalg.qr(torch.randn(32,8,generator=generator,dtype=torch.float64),mode='reduced')
            if not bool(r.diagonal().abs().gt(1e-8).all()):raise ValueError('Degenerate atom QR initialization')
            q=q*r.diagonal().sign()[None]
            torch.testing.assert_close(q.T@q,torch.eye(8,dtype=q.dtype),atol=1e-10,rtol=0)
            banks.append(q.T.float())
        with torch.no_grad():self.atoms.copy_(torch.stack(banks))

    def views(self,hidden,context,valid):
        clean=torch.where(valid[...,None],hidden,0.)
        x=direction(self.particle_out(F.gelu(self.particle_hidden(self.norm(clean)))))
        x=torch.where(valid[...,None],x,0.)
        atoms=direction(self.atoms)
        count=valid.sum(-1).to(x.dtype)
        scores=2*self.source_score(x).squeeze(-1).tanh()
        scores=torch.where(valid,scores,-torch.inf)
        source=torch.where(valid,.5/count[:,None]+.5*scores.softmax(-1),0.)
        proportions=.5/8+.5*(2*self.target_logits.tanh()).softmax(-1)
        delta=.1+.3*self.delta_score(x.sum(1)/count[:,None]).squeeze(-1).sigmoid()
        target=torch.cat((delta[:,None,None].expand(-1,10,1),
            (1-delta[:,None,None])*proportions[None]),-1)
        foreground=1-torch.einsum('bnd,ckd->bcnk',x,atoms)
        background=(1+.5*self.background_score(x).squeeze(-1).tanh())[:,None,:,None].expand(-1,10,-1,-1)
        cost=torch.cat((background,foreground),-1)
        cost=torch.where(valid[:,None,:,None],cost,0.)
        z=F.gelu(self.context(context))
        typed('views',x);typed('masses',source);typed('costs',cost)
        return x,atoms,source,target,proportions,delta,cost,z

    def forward_details(self,hidden,context,valid,*,solver=None):
        if hidden.ndim!=3 or hidden.shape[-1]!=128 or context.shape!=(len(hidden),128) or valid.shape!=hidden.shape[:2]:
            raise ValueError('Aligned hidden/context/mask required')
        if valid.dtype!=torch.bool or not bool(valid.any(-1).all()):raise ValueError('Every jet needs valid constituents')
        with torch.autocast(hidden.device.type,enabled=False):
            dtype=torch.float64 if self.atoms.dtype==torch.float64 else torch.float32
            with torch.profiler.record_function('template.views_masses'):
                x,atoms,a,b,proportions,delta,cost,z=self.views(hidden.to(dtype),context.to(dtype),valid)
            with torch.profiler.record_function('template.independent'):
                reference=independent_reference(cost,a,b,valid)
            with torch.profiler.record_function('template.matching'):
                plan=(solver or match)(cost,a,b,valid,checkpointed=self.checkpointed)
            with torch.profiler.record_function('template.summaries'):
                features,scalars,healthy=summarize(x,atoms,a,b,proportions,delta,valid,cost,plan,reference)
            with torch.profiler.record_function('template.scoring'):
                encoded=F.gelu(self.atom_out(F.gelu(self.atom_hidden(features))))
                mean=(proportions[None,:,:,None]*encoded).sum(-2)
                lme=torch.logsumexp(proportions.log()[None,:,:,None]+encoded,-2)
                fusion=torch.cat((mean,lme,z[:,None,:].expand(-1,10,-1),scalars),-1)
                raw=self.output(F.gelu(self.score_hidden(fusion))).squeeze(-1)
                n=valid.sum(-1).to(dtype)
                correction=(raw-raw.mean(-1,keepdim=True))*((n-1)/(n+3))[:,None]
            healthy=(healthy&torch.isfinite(correction)&torch.isfinite(self.atoms).all()
                &(self.atoms.norm(dim=-1)>=1e-3).all()&torch.isfinite(hidden.masked_fill(~valid[...,None],0)).all()
                &(a>=torch.where(valid,.5/valid.sum(-1,keepdim=True),0.)-2e-5).all(-1)[:,None]
                &((delta>=.1-2e-5)&(delta<=.4+2e-5))[:,None]&(proportions>=.5/8-2e-5).all())
            typed('correction',correction)
            record(dict(row_error=plan.row_error,target_error=plan.target_error,gap=scalars[...,2],
                delta=delta,source_effective=a.square().sum(-1).reciprocal(),target=proportions,
                correction=correction,atom_norm=self.atoms.norm(dim=-1)))
            return correction,healthy,dict(plan=plan,reference=reference,features=features,scalars=scalars,
                cost=cost,source=a,target=b,x=x,atoms=atoms,delta=delta,proportions=proportions)

    def forward(self,hidden,context,valid):
        correction,healthy,_=self.forward_details(hidden,context,valid)
        return correction,healthy
