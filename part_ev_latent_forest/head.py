"""Specified 56,228-parameter dependence pathway; one pure checkpointed core."""
import math
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
from .potentials import graph
from .inference import infer,HEALTH_FIELDS
from .readout import pool
from .observations import typed,RECORD,PHASE,recomputation,observe


def core(a,v,f,roots,alpha,theta,features,valid,identity=None,diagonal=None,joint_indices=None,joint_weights=None):
    with torch.autocast(a.device.type,enabled=False),torch.profiler.record_function('forest.core'):
        w,q,scale=graph(a,roots,alpha,theta,features,valid,diagonal=diagonal)
        result=infer(w,q,valid,v.double(),f.double(),primary=True,alpha=scale,
            identity=identity,joint_indices=joint_indices,joint_weights=joint_weights)
        health=torch.stack(tuple(result['health'].values()),-1)
        return result['nodes'],result['upper'],result['scalars'],result['p'],health.detach(),q.detach(),scale.detach()


class LatentForestHead(nn.Module):
    def __init__(self,*,seed=101,checkpointed=True):
        super().__init__();self.checkpointed=checkpointed
        self.norm=nn.LayerNorm(128,eps=1e-5)
        self.particle_hidden=nn.Linear(128,64);self.particle_out=nn.Linear(64,32)
        self.affinity=nn.Linear(32,16);self.root_score=nn.Linear(32,1,bias=False)
        self.alpha_score=nn.Linear(128,1);self.theta=nn.Parameter(torch.full((3,),-math.log(3.)))
        self.joint_feature=nn.Linear(32,16)
        self.node_hidden=nn.Linear(98,64);self.node_out=nn.Linear(64,32)
        self.context=nn.Linear(128,32);self.fusion=nn.Linear(238,128)
        self.output=nn.Linear(128,10,bias=False)
        self.register_buffer('identity',torch.eye(128,dtype=torch.float64))
        self.register_buffer('diagonal',torch.eye(128,dtype=torch.bool))
        self.register_buffer('joint_indices',torch.triu_indices(16,16))
        weights=torch.full((136,),math.sqrt(2.),dtype=torch.float64)
        self.register_buffer('joint_weights',torch.where(self.joint_indices[0]==self.joint_indices[1],torch.ones_like(weights),weights))
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:nn.init.zeros_(module.bias)
        nn.init.zeros_(self.root_score.weight);nn.init.zeros_(self.alpha_score.weight)
        nn.init.constant_(self.alpha_score.bias,math.log(8/3));nn.init.zeros_(self.output.weight)
        if sum(p.numel() for p in self.parameters())!=56228 or len(list(self.parameters()))!=23:
            raise ValueError('Frozen forest parameter/tensor inventory changed')

    def validate_buffers(self):
        device=self.identity.device;indices=torch.triu_indices(16,16,device=device)
        weights=torch.full((136,),math.sqrt(2.),dtype=torch.float64,device=device)
        expected=dict(identity=torch.eye(128,dtype=torch.float64,device=device),diagonal=torch.eye(128,dtype=torch.bool,device=device),
            joint_indices=indices,joint_weights=torch.where(indices[0]==indices[1],torch.ones_like(weights),weights))
        for name,value in expected.items():
            actual=getattr(self,name)
            if actual.dtype!=value.dtype or actual.shape!=value.shape or not torch.equal(actual,value):
                raise ValueError('Fixed forest buffer changed: '+name)

    def forward_details(self,hidden,context,features,valid,*,core_fn=None):
        self.validate_buffers()
        if (valid.dtype!=torch.bool or valid.ndim!=2 or not bool(valid.any(-1).all())
                or hidden.shape!=valid.shape+(128,) or features.shape!=valid.shape+(17,)
                or context.shape!=(len(valid),128)):
            raise ValueError('Aligned native forest views required')
        clean=torch.where(valid[...,None],hidden,0.);features=torch.where(valid[...,None],features,0.)
        if not all(bool(torch.isfinite(t).all()) for t in (clean,features,context,*self.parameters())):
            raise FloatingPointError('Nonfinite forest neural inputs/parameters')
        dtype=torch.float64 if self.output.weight.dtype==torch.float64 else torch.float32
        with torch.autocast(hidden.device.type,enabled=False):
            normalized=typed('norm',self.norm(clean.to(dtype)))
        h=self.particle_out(F.gelu(self.particle_hidden(normalized)))
        a=self.affinity(h);ff=self.joint_feature(h)
        if not all(bool(torch.isfinite(torch.where(valid[...,None],value,0.)).all()) for value in (h,a,ff)):
            raise FloatingPointError('Nonfinite projected forest state before bounded transforms')
        with torch.autocast(hidden.device.type,enabled=False):
            v=typed('bounded_values',h.to(dtype).tanh());f=typed('bounded_features',ff.to(dtype).tanh())
            root=self.root_score(h.to(dtype)).squeeze(-1);alpha=self.alpha_score(context.to(dtype)).squeeze(-1)
            typed('scores',root);typed('scores',alpha)
        size=valid.shape[1]
        args=(a,v,f,root,alpha,self.theta,features[...,[15,16,11,13]],valid,
              self.identity[:size,:size],self.diagonal[:size,:size],self.joint_indices,self.joint_weights)
        fn=core if core_fn is None else core_fn
        if self.checkpointed and torch.is_grad_enabled():
            with set_checkpoint_early_stop(False):
                nodes,joint,scalars,p,health,q,scale=checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=False,
                    context_fn=lambda:(nullcontext(),recomputation()))
        else:nodes,joint,scalars,p,health,q,scale=fn(*args)
        g=F.gelu(self.node_out(F.gelu(self.node_hidden(nodes.to(dtype)))))
        pooled=pool(g,p,valid);z=F.gelu(self.context(context.to(dtype)))
        fused=torch.cat((pooled,joint,z.double(),scalars),-1).to(dtype)
        if fused.shape!=(len(valid),238):raise ValueError('Forest fusion shape changed')
        learned=F.gelu(self.fusion(fused))
        with torch.autocast(hidden.device.type,enabled=False):
            aout=self.output(learned.to(dtype));n=valid.sum(-1).to(dtype)
            correction=typed('correction',(aout-aout.mean(-1,keepdim=True))*((n-1)/(n+3))[:,None])
        if not bool(correction.isfinite().all()):raise FloatingPointError('Nonfinite forest correction before backward')
        row=RECORD.get()
        if row is not None and PHASE.get()!='recompute':
            row.update(schema='latent_forest_health_v1',trajectory='latent_forest_trajectory_v1',
                inventory=dict(graphs=1,core_dtype='torch.float64',failures=0))
            population=row.setdefault('population',dict(events=0,valid_nodes=0,singletons=0,valid_pairs=0))
            for key,value in dict(events=len(valid),valid_nodes=int(n.sum()),singletons=int((n==1).sum()),valid_pairs=int((n*(n-1)).sum())).items():
                population[key]+=value
            observe('health',**{key:health[...,i] for i,key in enumerate(HEALTH_FIELDS)})
            observe('summary',q=q[valid],alpha=scale,correction=correction,
                **{key:scalars[:,i] for i,key in enumerate(('multiplicity','root_fraction','variance_fraction','entropy_fraction','distinct_support','effective_fraction'))})
        healthy=torch.ones_like(correction,dtype=torch.bool)
        return correction,healthy,dict(nodes=nodes,joint=joint,scalars=scalars,p=p,health=health,q=q,alpha=scale)

    def forward(self,hidden,context,features,valid):
        correction,healthy,_=self.forward_details(hidden,context,features,valid)
        return correction,healthy
