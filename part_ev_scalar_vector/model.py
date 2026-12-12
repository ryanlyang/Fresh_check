"""Full independent replacement: twelve blocks and no State-EV backbone."""
from contextlib import nullcontext
import importlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
from .block import Block
from .attention import VectorLinear
from .norm import Norm
from .geometry import condition,dot,dtype
from .observations import finite,typed,recomputation,observe
from .config import COUNTS,SCIENCE,CLASSES

class ScalarVectorTransformer(nn.Module):
    def __init__(self,*,width=128,vector_width=32,heads=8,depth=12,trim=True,
                 checkpointed=True,query_chunk=32,seed=101):
        super().__init__()
        self.width=width;self.vector_width=vector_width;self.heads=heads;self.depth=depth
        self.checkpointed=checkpointed;self.query_chunk=query_chunk
        Trimmer=importlib.import_module('weaver.nn.model.ParticleTransformer').SequenceTrimmer
        self.trimmer=Trimmer(enabled=trim)
        self.register_buffer('metric',torch.tensor([1.,-1.,-1.,-1.]))
        self.register_buffer('observer',torch.tensor([1.,0.,0.,0.]))
        self.register_buffer('beam',torch.tensor([0.,0.,0.,1.]))
        self.embed1=nn.Linear(19,width);self.embed2=nn.Linear(width,width)
        self.jet_token=nn.Parameter(torch.empty(width));self.jet_stats=nn.Linear(2,width,bias=False)
        self.vector_input=VectorLinear(3,vector_width)
        self.blocks=nn.ModuleList(Block(width,vector_width,heads,depth,query_chunk) for _ in range(depth))
        self.final_norm=Norm(width,vector_width)
        self.classifier1=nn.Linear(width+3*vector_width,width);self.classifier2=nn.Linear(width,10)
        self.initialize(seed)

    def initialize(self,seed):
        generator=torch.Generator(device='cpu').manual_seed(seed)
        for name,value in sorted(self.named_parameters()):
            if name=='jet_token':nn.init.normal_(value,0,.02,generator=generator)
            elif name.endswith('_gain'):nn.init.ones_(value)
            elif name.endswith('.bias'):nn.init.zeros_(value)
            else:nn.init.xavier_uniform_(value,gain=1,generator=generator)

    def validate_buffers(self):
        for name,values in (('metric',[1,-1,-1,-1]),('observer',[1,0,0,0]),('beam',[0,0,0,1])):
            value=getattr(self,name)
            if not torch.equal(value,value.new_tensor(values)):raise ValueError('Fixed representation buffer changed: '+name)

    def forward_core(self,ordinary,momentum,valid,*,references=None,masks=None,return_states=False):
        if (ordinary.ndim!=3 or ordinary.shape[-1]!=19 or momentum.shape!=(*ordinary.shape[:2],4)
                or valid.shape!=ordinary.shape[:2] or valid.dtype!=torch.bool or not bool(valid.any(-1).all())):
            raise ValueError('Malformed already-trimmed core input')
        ordinary=torch.where(valid[...,None],ordinary,0);momentum=torch.where(valid[...,None],momentum,0)
        finite(ordinary,'valid ordinary inputs');finite(momentum,'valid momentum inputs')
        observer,beam=(self.observer,self.beam) if references is None else references
        lab=references is None
        q,mean,loga=condition(momentum,valid,observer,lab=lab)
        features=self.embed2(F.gelu(self.embed1(ordinary),approximate='none')).to(dtype(ordinary))
        features=torch.where(valid[...,None],features,0)
        stats=torch.stack((valid.sum(-1).to(dtype(ordinary))/128,loga),-1)
        jet=self.jet_token+self.jet_stats(stats).to(dtype(ordinary))
        s=torch.cat((jet[:,None],features),1)
        all_q=torch.cat((mean[:,None],q),1)
        refs=torch.stack((all_q,observer.expand_as(all_q),beam.expand_as(all_q)),2)
        v=self.vector_input(refs);m=torch.cat((torch.ones_like(valid[:,:1]),valid),1)
        v=torch.where(m[...,None,None],v,0)
        for i,block in enumerate(self.blocks):
            block_masks=None if masks is None else masks[i]
            if self.checkpointed and torch.is_grad_enabled():
                def call(ss,vv,mm,uu,*,current=block,current_masks=block_masks):
                    return current(ss,vv,mm,uu,lab,current_masks)
                with set_checkpoint_early_stop(False):
                    s,v=checkpoint(call,s,v,m,observer,use_reentrant=False,preserve_rng_state=True,
                                   context_fn=lambda:(nullcontext(),recomputation()))
            else:s,v=block(s,v,m,observer,lab,block_masks)
        with torch.profiler.record_function('scalar_vector.readout'):
            ns,nv=self.final_norm(s[:,0],v[:,0],observer,lab)
            with torch.autocast(s.device.type,enabled=False):
                readout=torch.stack((torch.asinh(dot(nv,observer)),torch.asinh(dot(nv,beam)),
                                     torch.asinh(.5*dot(nv,nv))),-1).flatten(-2)
                typed('readout',readout)
                observe('readout',scalar=ns,vector_projection=readout)
            logits=self.classifier2(F.gelu(self.classifier1(torch.cat((ns,readout),-1)),approximate='none'))
            finite(logits,'classification logits')
            return (logits,s,v,m,loga) if return_states else logits

    def forward(self,points,features,vectors,mask):
        self.validate_buffers()
        shape=mask.shape
        if (mask.ndim!=3 or shape[1]!=1 or not 1<=shape[2]<=128 or shape[0]<1
                or any(v.shape!=(shape[0],c,shape[2]) for v,c in zip((points,features,vectors,mask),(2,17,4,1)))
                or not bool(mask.bool().any(-1).all())):raise ValueError('Four aligned nonempty native inputs required')
        if not all(bool(torch.isfinite(v).all()) for v in (points,features,vectors,mask)):
            raise ValueError('Nonfinite public native input')
        with torch.no_grad():
            ordinary,vectors,mask,_=self.trimmer(torch.cat((features,points),1),vectors,mask,None)
        return self.forward_core(ordinary.transpose(1,2),vectors[:,[3,0,1,2]].transpose(1,2),mask[:,0].bool())

def build_model(arm='candidate',*,seed=101,trim=True,checkpointed=True,query_chunk=32):
    if arm=='control':
        from part_ev_state_compare.model import build_model as reference
        from part_ev_fullscale.checkpoint import seed_everything
        seed_everything(seed);return reference('state_layerwise',seed=seed,trim=trim)
    if arm!='candidate':raise ValueError('Unknown scalar/vector arm')
    with torch.random.fork_rng(devices=[]):
        model=ScalarVectorTransformer(seed=seed,trim=trim,checkpointed=checkpointed,query_chunk=query_chunk)
    if sum(p.numel() for p in model.parameters())!=COUNTS['candidate']:raise ValueError('Scalar/vector parameter contract changed')
    inventory(model);return model

def inventory(model):
    entries=list(model.named_parameters(remove_duplicate=False))
    if len({id(p) for _,p in entries})!=len(entries):raise ValueError('Parameter aliases forbidden')
    return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in entries]

def deployment():
    return dict(schema='scalar_vector_deployment_v1',architecture='candidate',
        parameters=COUNTS['candidate'],science=SCIENCE,classes=CLASSES,whole_model=True,
        particle_limit=128,token_limit=129,precision='fp32_with_input_fp64',
        inputs=[dict(name=n,channels=c) for n,c in [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]])
