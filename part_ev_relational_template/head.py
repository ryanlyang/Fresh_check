"""Learned class graphs sharing one node-and-relation correspondence."""
import hashlib
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .matching import direction,match
from .relations import make_relation_operators,template_moments
from .summaries import assemble_features
from .observations import typed,RECORD,observe,threshold,recomputation

class RelationalTemplateHead(nn.Module):
    def __init__(self,*,seed=101,checkpointed=True):
        super().__init__();self.checkpointed=checkpointed
        self.norm=nn.LayerNorm(128,eps=1e-5)
        self.particle_hidden=nn.Linear(128,64);self.particle_out=nn.Linear(64,32)
        self.source_score=nn.Linear(32,1);self.background_score=nn.Linear(32,1);self.delta_score=nn.Linear(32,1)
        self.context=nn.Linear(128,32)
        self.atoms=nn.Parameter(torch.empty(10,8,32));self.target_logits=nn.Parameter(torch.zeros(10,8))
        self.edge_logits=nn.Parameter(torch.empty(10,36,4))
        self.atom_hidden=nn.Linear(42,64);self.atom_out=nn.Linear(64,32)
        self.score_hidden=nn.Linear(108,64);self.output=nn.Linear(64,1,bias=False)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:nn.init.zeros_(module.bias)
        for module in (self.source_score,self.background_score,self.delta_score,self.output):
            nn.init.zeros_(module.weight)
            if module.bias is not None:nn.init.zeros_(module.bias)
        banks=[]
        for c in range(10):
            key=int.from_bytes(hashlib.sha256(f'{seed}:relational-template-atoms-v1:{c}'.encode()).digest()[:8],'little')%(2**63-1)
            generator=torch.Generator().manual_seed(key)
            q,r=torch.linalg.qr(torch.randn(32,8,generator=generator,dtype=torch.float64),mode='reduced')
            if not bool(r.diagonal().abs().gt(1e-8).all()):raise ValueError('Degenerate QR bank')
            q=q*r.diagonal().sign()[None]
            torch.testing.assert_close(q.T@q,torch.eye(8,dtype=q.dtype),rtol=0,atol=1e-10)
            banks.append(q.T.float())
        index=torch.triu_indices(8,8);diagonal=index[0]==index[1]
        base=torch.where(diagonal[:,None],torch.tensor([.05,.01,.01,.10]),torch.tensor([.30,.05,.05,.50]))
        with torch.no_grad():
            self.atoms.copy_(torch.stack(banks))
            self.edge_logits.copy_(torch.logit(base)[None]+.2*torch.randn_like(self.edge_logits))

    def make_views_masses(self,hidden,context,valid):
        dtype=torch.float64 if self.atoms.dtype==torch.float64 else torch.float32
        with torch.autocast(hidden.device.type,enabled=False):
            clean=torch.where(valid[...,None],hidden,0.).to(dtype)
            norm=self.norm(clean)
        q=self.particle_out(F.gelu(self.particle_hidden(norm)))
        z=F.gelu(self.context(context.to(dtype)))
        with torch.autocast(hidden.device.type,enabled=False):x=torch.where(valid[...,None],direction(q.to(dtype)),0.);atoms=direction(self.atoms)
        # Scorers are neural operators under native AMP, parameterizations FP32.
        score=self.source_score(x).squeeze(-1);background=self.background_score(x).squeeze(-1)
        count=valid.sum(-1).to(dtype)
        delta_logit=self.delta_score(x.sum(1)/count[:,None]).squeeze(-1)
        with torch.autocast(hidden.device.type,enabled=False):
            scores=torch.where(valid,2*score.to(dtype).tanh(),-torch.inf)
            a=torch.where(valid,.5/count[:,None]+.5*scores.softmax(-1),0.)
            bhat=.5/8+.5*(2*self.target_logits.tanh()).softmax(-1)
            probability=delta_logit.to(dtype).sigmoid();delta=.1+.3*probability
            b=torch.cat((delta[:,None,None].expand(-1,10,1),(1-delta[:,None,None])*bhat[None]),-1)
            foreground=1-torch.einsum('bnd,ckd->bcnk',x,atoms)
            back=(1+.5*background.to(dtype).tanh())[:,None,:,None].expand(-1,10,-1,-1)
            cost=torch.where(valid[:,None,:,None],torch.cat((back,foreground),-1),0.)
            typed('directions',x);typed('masses',a);typed('costs',cost)
        return x,atoms,a,b,bhat,delta,cost,z,probability

    def _readout(self,x,atoms,a,b,bhat,delta,valid,cost,p,logp,dense,squares,powers,beta,nu,z):
        with torch.profiler.record_function('relational.readout'):
            features,scalars,healthy=assemble_features(x,atoms,a,b,bhat,delta,valid,cost,p,logp,(dense,squares,powers),beta,nu)
            dtype=self.atoms.dtype
            encoded=F.gelu(self.atom_out(F.gelu(self.atom_hidden(features.to(dtype)))))
            with torch.autocast(x.device.type,enabled=False):
                mean=(bhat.double()[None,:,:,None]*encoded.double()).sum(-2)
                lme=torch.logsumexp(bhat.double().log()[None,:,:,None]+encoded.double(),-2)
                fusion=torch.cat((mean,lme,z.double()[:,None,:].expand(-1,10,-1),scalars),-1).to(dtype)
                typed('pool',mean)
            hidden=F.gelu(self.score_hidden(fusion))
            with torch.autocast(x.device.type,enabled=False):
                raw=self.output(typed('correction',hidden.to(dtype))).squeeze(-1)
                n=valid.sum(-1).to(dtype)
                correction=(raw-raw.mean(-1,keepdim=True))*((n-1)/(n+3))[:,None]
                typed('correction',correction)
            return correction,healthy,features,scalars

    def forward_details(self,hidden,context,features,valid,*,solver=None):
        if (hidden.ndim!=3 or hidden.shape[-1]!=128 or context.shape!=(len(hidden),128)
                or features.shape!=hidden.shape[:2]+(17,) or valid.shape!=hidden.shape[:2]
                or valid.dtype!=torch.bool or not bool(valid.any(-1).all())):raise ValueError('Aligned nonempty post-trim views required')
        if not bool(torch.stack([torch.isfinite(p).all() for p in self.parameters()]).all()):
            raise FloatingPointError('Nonfinite matching parameter before backward')
        clean=torch.where(valid[...,None],features,0.)
        if (not bool(torch.isfinite(clean).all()) or not bool(torch.isfinite(torch.where(valid[...,None],hidden,0.)).all())
                or not bool(clean[...,[11,13]].abs().le(1+2e-5).all())):raise FloatingPointError('Invalid processed detector views')
        with torch.profiler.record_function('relational.views'):
            x,atoms,a,b,bhat,delta,cost,z,probability=self.make_views_masses(hidden,context,valid)
        relations=make_relation_operators(x,clean,valid);beta,nu=template_moments(self.edge_logits)
        if solver is None:plan=match(cost,a,b,valid,relations,beta,nu,checkpointed=self.checkpointed)
        else:plan=solver(cost,a,b,valid,relations,beta,nu,checkpointed=False)
        args=(x,atoms,a,b,bhat,delta,valid,cost,plan.plan,plan.log_plan,*relations,beta,nu,z)
        if self.checkpointed and torch.is_grad_enabled():
            correction,healthy,af,scalars=checkpoint(self._readout,*args,use_reentrant=False,preserve_rng_state=False,
                context_fn=lambda:(nullcontext(),recomputation()))
        else:correction,healthy,af,scalars=self._readout(*args)
        healthy=(healthy&plan.healthy&torch.isfinite(correction)&torch.isfinite(self.atoms).all()
            &(self.atoms.norm(dim=-1)>=1e-3).all()&torch.isfinite(beta).all()&torch.isfinite(nu).all()
            &(cost.amin((-1,-2))>=-2e-5)&(cost.amax((-1,-2))<=2+2e-5)
            &(a>=torch.where(valid,.5/valid.sum(-1,keepdim=True),0.)-2e-5).all(-1)[:,None]
            &(bhat>=.5/8-2e-5).all()&((delta>=.1-2e-5)&(delta<=.4+2e-5))[:,None])
        if not bool(healthy.all()):raise FloatingPointError('Relational solver/template/summary health failed before backward')
        row=RECORD.get()
        if row is not None:
            n=valid.sum(-1)
            row.update(schema='relational_template_health_v1',trajectory='relational_template_trajectory_v1',
                population=dict(jets=len(valid),valid_particles=int(n.sum()),singletons=int((n==1).sum())),
                inventory=dict(classes=10,atoms=8,relations=4,outer_updates=8,sweeps=32))
            for i,(re,ce,j,s,displacement) in enumerate(plan.history):
                observe('outer_'+str(i),row_error=re,target_error=ce,objective=j,surrogate=s,displacement=displacement)
            observe('summary',energy=scalars[...,1],competition=scalars[...,4],pair_fraction=scalars[...,11],
                delta=delta,atom_norm=self.atoms.norm(dim=-1),correction=correction)
            threshold('saturated',torch.cat((probability.flatten(),self.edge_logits.double().sigmoid().flatten())),low=.01,high=.99)
            threshold('near_zero',scalars[...,1],low=1e-10)
        return correction,healthy,dict(plan=plan,x=x,atoms=atoms,source=a,target=b,proportions=bhat,delta=delta,
            cost=cost,relations=relations,beta=beta,nu=nu,features=af,scalars=scalars)

    def forward(self,hidden,context,features,valid):
        correction,healthy,_=self.forward_details(hidden,context,features,valid)
        return correction,healthy
