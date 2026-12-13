"""Twelve-block independent field backbone and invariant constituent readout."""
from contextlib import nullcontext
import importlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
from .block import Block
from .norm import RMSNorm
from .geometry import geometry
from .measures import measures
from .observations import real_dtype,typed,finite,recomputation,RECORD
from .config import COUNTS,TENSORS,SCIENCE,CLASSES

class ParticleFieldTransformer(nn.Module):
    def __init__(self,*,width=128,depth=12,channels=32,rank=8,eta_modes=8,phi_frequencies=16,
                 trim=True,checkpointed=True,seed=101):
        super().__init__();self.width=width;self.depth=depth;self.channels=channels
        self.eta_modes=eta_modes;self.phi_frequencies=phi_frequencies;self.checkpointed=checkpointed
        self.trimmer=importlib.import_module('weaver.nn.model.ParticleTransformer').SequenceTrimmer(enabled=trim)
        self.register_buffer('basis_spec',torch.tensor([.3,.2,20.,1.,.25,1e-5],dtype=torch.float64))
        self.embed1=nn.Linear(23,width);self.embed2=nn.Linear(width,width)
        self.blocks=nn.ModuleList(Block(width,channels,rank,eta_modes,phi_frequencies,depth,i) for i in range(depth))
        self.final_norm=RMSNorm(width);self.final_score=nn.Linear(width,1)
        self.classifier1=nn.Linear(2*width+4,width);self.classifier2=nn.Linear(width,10)
        self.initialize(seed)

    def initialize(self,seed):
        generator=torch.Generator(device='cpu').manual_seed(seed)
        for name,value in sorted(self.named_parameters()):
            if name.endswith('.gain'):nn.init.ones_(value)
            elif name.endswith('.bias'):nn.init.zeros_(value)
            elif name.endswith(('.theta_R','.theta_I')):nn.init.normal_(value,0,.1/math.sqrt(self.eta_modes),generator=generator)
            elif name.endswith(('.U','.D')):
                for s in range(2):nn.init.xavier_uniform_(value[s],gain=1,generator=generator)
            else:nn.init.xavier_uniform_(value,gain=1,generator=generator)

    def validate_buffers(self):
        if not torch.equal(self.basis_spec,self.basis_spec.new_tensor([.3,.2,20.,1.,.25,1e-5])):raise ValueError('Fixed field basis/scales changed')

    def forward_core(self,ordinary,momentum,valid,*,masks=None,return_states=False):
        self.validate_buffers()
        if (ordinary.ndim!=3 or ordinary.shape[-1]!=19 or momentum.shape!=(*ordinary.shape[:2],4)
                or valid.shape!=ordinary.shape[:2] or valid.dtype!=torch.bool or not bool(valid.any(-1).all())):
            raise ValueError('Aligned nonempty already-trimmed field core required')
        x=torch.where(valid[...,None],ordinary,0);p=torch.where(valid[...,None],momentum,0)
        finite(x,'valid ordinary inputs');finite(p,'valid momentum inputs')
        geometry_args=geometry(x[...,17:19],p[...,3],valid,eta_modes=self.eta_modes,phi_frequencies=self.phi_frequencies)
        psi,kernel,raw_e,total,fractions,floor,count=geometry_args
        row=RECORD.get()
        if row is not None:
            import hashlib
            row.update(population=dict(jets=len(valid),valid_particles=int(valid.sum()),singletons=int((count==1).sum()),
                zero_energy_jets=int((total==0).sum()),eta_tails=int(((x[...,17].abs()>.9)&valid).sum())),
                input_sha256=hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()+p.detach().cpu().contiguous().numpy().tobytes()+valid.cpu().numpy().tobytes()).hexdigest(),
                inventory=dict(depth=self.depth,eta_modes=self.eta_modes,phi_frequencies=self.phi_frequencies,channels=self.channels))
        dtype=real_dtype(x)
        with torch.autocast(x.device.type,enabled=False):scaled=typed('input_asinh',torch.asinh(p.double()/20)).to(dtype)
        h=self.embed2(F.gelu(self.embed1(torch.cat((x,scaled),-1)),approximate='none')).to(dtype)
        h=torch.where(valid[...,None],h,0)
        for i,block in enumerate(self.blocks):
            explicit=None if masks is None else masks[i]
            if self.checkpointed and torch.is_grad_enabled():
                def call(hh,mm,*geo,current=block,drop=explicit):return current(hh,mm,*geo,masks=drop)
                with set_checkpoint_early_stop(False):
                    h=checkpoint(call,h,valid,*geometry_args,use_reentrant=False,preserve_rng_state=True,
                        context_fn=lambda:(nullcontext(),recomputation()))
            else:h=block(h,valid,*geometry_args,masks=explicit)
        with torch.profiler.record_function('particle_field.readout'):
            normalized=self.final_norm(h);score=self.final_score(normalized).squeeze(-1).to(dtype)
            mu,stats=measures(score,valid,raw_e,total,fractions,floor,count)
            with torch.autocast(x.device.type,enabled=False):
                pooled=typed('pool',torch.cat([torch.bmm(mu[:,s,None],normalized).squeeze(1) for s in range(2)]+[stats],-1))
            logits=self.classifier2(F.gelu(self.classifier1(pooled),approximate='none'))
            finite(logits,'classification logits')
            return (logits,h,mu,stats) if return_states else logits

    def forward(self,points,features,vectors,mask):
        self.validate_buffers()
        if (mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[2]<=128 or mask.shape[0]<1
                or any(v.shape!=(mask.shape[0],c,mask.shape[2]) for v,c in zip((points,features,vectors,mask),(2,17,4,1)))
                or not bool(mask.bool().any(-1).all()) or not bool(((mask==0)|(mask==1)).all())):
            raise ValueError('Four aligned nonempty native inputs and 0/1 mask required')
        if not all(bool(torch.isfinite(v).all()) for v in (points,features,vectors,mask)):raise ValueError('Nonfinite public native input')
        if bool(((vectors[:,3]<0)&mask[:,0].bool()).any()):raise ValueError('Negative valid energy; no clipping/repair')
        with torch.no_grad():ordinary,vectors,mask,_=self.trimmer(torch.cat((features,points),1),vectors,mask,None)
        return self.forward_core(ordinary.transpose(1,2),vectors.transpose(1,2),mask[:,0].bool())

def build_model(arm='candidate',*,seed=101,trim=True,checkpointed=True):
    if arm=='control':
        from part_ev_state_compare.model import build_model as reference
        from part_ev_fullscale.checkpoint import seed_everything
        seed_everything(seed);return reference('state_layerwise',seed=seed,trim=trim)
    if arm!='candidate':raise ValueError('Unknown particle-field arm')
    with torch.random.fork_rng(devices=[]):model=ParticleFieldTransformer(seed=seed,trim=trim,checkpointed=checkpointed)
    rows=inventory(model)
    if len(rows)!=TENSORS or sum(r['parameters'] for r in rows)!=COUNTS['candidate']:raise ValueError('Particle-field inventory contract changed')
    return model

def inventory(model):
    rows=list(model.named_parameters(remove_duplicate=False))
    if len({id(p) for _,p in rows})!=len(rows):raise ValueError('Parameter aliases forbidden')
    return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in rows]

def deployment():
    return dict(schema='particle_field_deployment_v1',architecture='candidate',parameters=COUNTS['candidate'],
        science=SCIENCE,classes=CLASSES,whole_model=True,particle_limit=128,precision='fp32_with_input_fp64',
        inputs=[dict(name=n,channels=c) for n,c in [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]])
