"""Eight persistent four-family stages with one final fusion and native readout."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from part_ev_fullscale.model import reference_metadata,reference_config
from .config import COUNTS,FAMILIES,SCIENCE
from .inputs import canonical,mixing_matrix,partition,validate_inputs
from .pairs import PairEncoder
from .block import AxialStage
from .attention import norm,dtype

class MeasurementAxialTransformer(nn.Module):
    def __init__(self,*,seed=101,trim=True,checkpointed=True,query_chunk=32,mixed=False,identity=False):
        super().__init__();reference_metadata()
        from weaver.nn.model.ParticleTransformer import ParticleTransformer
        self.checkpointed=checkpointed;self.query_chunk=query_chunk
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            scaffold=ParticleTransformer(**reference_config(trim=trim,use_amp=False))
            self.trimmer=scaffold.trimmer;self.pair=PairEncoder(scaffold.pair_embed)
            self.cls_blocks=scaffold.cls_blocks;self.cls_token=scaffold.cls_token
            self.final_norm=scaffold.norm;self.classifier=scaffold.fc
            self.family_embed=nn.ModuleList(nn.Sequential(nn.Linear(len(indices),64),nn.GELU(approximate='none'),nn.Linear(64,64)) for indices in FAMILIES)
            self.family_identity=nn.Parameter(torch.empty(4,64))
            self.stages=nn.ModuleList(AxialStage(query_chunk,identity=identity) for _ in range(8))
            self.final_family_norm=nn.ModuleList(nn.LayerNorm(64,eps=1e-5) for _ in range(4))
            self.fusion=nn.Linear(256,128);self.count_map=nn.Linear(1,128,bias=False)
            self.initialize(seed)
        self.register_buffer('input_mixing',mixing_matrix(mixed))
        self.mixed=mixed;self.identity=identity

    def initialize(self,seed):
        value=int.from_bytes(hashlib.sha256(f'{seed}:measurement-axial-v1'.encode()).digest()[:8],'little')%(2**63)
        generator=torch.Generator().manual_seed(value)
        retained=('pair.','cls_blocks.','cls_token','final_norm.','classifier.')
        for name,p in sorted(self.named_parameters()):
            if name.startswith(retained):continue
            if name=='family_identity':nn.init.normal_(p,0,.02,generator=generator)
            elif name.endswith('.ev'):
                for head in p:nn.init.xavier_uniform_(head,generator=generator)
            elif name.endswith('.state_output'):nn.init.normal_(p,0,.02,generator=generator)
            elif name.endswith('.bias'):nn.init.zeros_(p)
            elif p.ndim==1:nn.init.ones_(p)
            else:nn.init.xavier_uniform_(p,generator=generator)

    def validate_buffers(self):
        expected=mixing_matrix(self.mixed).to(self.input_mixing.device)
        if not torch.equal(expected,self.input_mixing):raise ValueError('Fixed input mixing changed')

    def fixed_buffers(self):return {'input_mixing':self.input_mixing}

    def forward_core(self,points,features,vectors,mask,*,masks=None,return_states=False,fixed_geometry=None):
        valid=validate_inputs(points,features,vectors,mask)
        with torch.profiler.record_function('axial.inputs'):
            x=canonical(points,features,vectors,valid,self.input_mixing)
            h=torch.stack([self.family_embed[g](part) for g,part in enumerate(partition(x))],2).to(dtype(x))
            h=(h+self.family_identity).masked_fill(~valid[...,None,None],0)
        with torch.profiler.record_function('axial.pairs'):
            z,bias=self.pair(vectors,valid,fixed_geometry=fixed_geometry)
        states=[]
        for i,stage in enumerate(self.stages):
            sm=None if masks is None else masks[i]
            def call(h,z,bi,valid,stage=stage,sm=sm):
                return stage(h,z,bi,valid,checkpointed=self.checkpointed,masks=sm)
            if self.checkpointed and self.training and torch.is_grad_enabled():
                with torch.profiler.record_function('axial.recompute'):
                    h=checkpoint(call,h,z,bias[i],valid,use_reentrant=False,preserve_rng_state=True)
            else:h=call(h,z,bias[i],valid)
            if return_states:states.append(h)
        with torch.profiler.record_function('axial.fusion'):
            final=torch.cat([norm(h[:,:,g],ln.weight,ln.bias) for g,ln in enumerate(self.final_family_norm)],-1)
            fused=F.gelu(self.fusion(final),approximate='none').masked_fill(~valid[...,None],0)
        with torch.profiler.record_function('axial.readout'):
            cls=self.cls_token.expand(1,len(valid),-1)+self.count_map(valid.sum(-1,keepdim=True).to(dtype(x))/128).unsqueeze(0)
            for block in self.cls_blocks:cls=block(fused.transpose(0,1),x_cls=cls,padding_mask=~valid)
            logits=self.classifier(self.final_norm(cls).squeeze(0))
        return (logits,states,fused) if return_states else logits

    def forward(self,points,features,vectors,mask):
        valid=validate_inputs(points,features,vectors,mask)
        if self.trimmer.enabled and not self.training:
            prefix=torch.arange(valid.shape[1],device=valid.device)[None]<valid.sum(-1,keepdim=True)
            if not torch.equal(prefix,valid):raise ValueError('Native evaluation trimming requires prefix-valid mask')
        aligned=torch.cat((features,points),1)
        with torch.no_grad():
            x,v,m,_=self.trimmer(aligned,vectors,mask.bool(),None)
        return self.forward_core(x[:,17:],x[:,:17],v,m)

def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True,query_chunk=32):
    if architecture=='control':
        from part_ev_state_compare.model import build_model as reference
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);return reference('state_layerwise',seed=seed,trim=trim)
    if architecture not in ('candidate','mixed','identity'):raise ValueError('Unknown axial architecture')
    model=MeasurementAxialTransformer(seed=seed,trim=trim,checkpointed=checkpointed,
                                      query_chunk=query_chunk,mixed=architecture=='mixed',identity=False)
    if architecture=='identity':
        # Initialize the full primary first: removing Q/K must not redraw V or
        # change any later parameter's private-generator position.
        with torch.random.fork_rng(devices=[]):
            for stage in model.stages:
                old=stage.family.qkv;value=nn.Linear(64,64,bias=False)
                with torch.no_grad():value.weight.copy_(old.weight[128:])
                stage.family.qkv=value;stage.family.identity=True
        model.identity=True
    expected=COUNTS['candidate']-(65536 if architecture=='identity' else 0)
    if sum(p.numel() for p in model.parameters())!=expected:raise ValueError('Axial parameter count differs')
    if architecture!='identity' and len(list(model.parameters()))!=595:raise ValueError('Axial tensor inventory differs')
    return model

def inventory(model):return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in model.named_parameters()]

def deployment(arm='candidate'):return dict(architecture=arm,parameters=COUNTS[arm],science=SCIENCE if arm=='candidate' else 'full_all_eight_state_layerwise')
