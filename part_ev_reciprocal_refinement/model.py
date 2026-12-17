"""Two native State-EV blocks, three twice-applied macros, native class readout."""
import torch
from torch import nn
from weaver.nn.model.ParticleTransformer import ParticleTransformer
from part_ev_fullscale.model import ParticleTransformerWrapper
from part_ev_state_compare.model import build_model as reference,state_branches
from .pairs import RefinementPairs
from .refinement import RefinementMacro
from .config import COUNTS,SCIENCE

def validate_inputs(points,features,vectors,mask):
    if mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[-1]<=128:raise ValueError('Native mask/capacity')
    b,_,n=mask.shape
    if b<1 or any(t.shape!=(b,c,n) for t,c in zip((points,features,vectors),(2,17,4))):raise ValueError('Native tensor shapes')
    if mask.dtype!=torch.bool and not bool((mask.isfinite()&((mask==0)|(mask==1))).all()):raise ValueError('Finite binary mask')
    valid=mask[:,0].bool()
    if not bool(valid.any(-1).all()):raise ValueError('Empty jet')
    if any(not bool(t.isfinite().all()) for t in (points,features,vectors)):raise FloatingPointError('Native wrapped inputs must remain finite')
    return valid

class RefinementTransformer(ParticleTransformer):
    def forward(self,x,v=None,mask=None,uu=None,uu_idx=None):
        if uu is not None or uu_idx is not None:raise ValueError('Only locked native input information is authorized')
        with torch.no_grad():
            x,v,mask,uu=self.trimmer(x,v,mask,uu);padding_mask=~mask.squeeze(1)
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            x=self.embed(x).masked_fill(~mask.permute(2,0,1),0)
            dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
            with torch.autocast(x.device.type,enabled=False):anchor=x.transpose(0,1).to(dtype).clone()
            with torch.profiler.record_function('refinement.physical_pairs'):
                attn_mask=self.pair_embed(v,uu).view(-1,v.size(-1),v.size(-1))
            with torch.profiler.record_function('refinement.early_State_EV'):
                for block in self.blocks:x=block(x,x_cls=None,padding_mask=padding_mask,attn_mask=attn_mask)
            with torch.autocast(x.device.type,enabled=False):state=x.transpose(0,1).to(dtype).masked_fill(padding_mask[...,None],0)
            for macro,bias in zip(self.macros,self.pair_embed.macro_biases):state=macro(state,anchor,bias,~padding_mask)
            x=state.transpose(0,1)
            with torch.profiler.record_function('refinement.class_readout'):
                cls_tokens=self.cls_token.expand(1,x.size(1),-1)
                for block in self.cls_blocks:cls_tokens=block(x,x_cls=cls_tokens,padding_mask=padding_mask)
                x_cls=self.norm(cls_tokens).squeeze(0)
                if self.fc is None:return x_cls
                output=self.fc(x_cls)
                return torch.softmax(output,dim=1) if self.for_inference else output

class RefinementWrapper(ParticleTransformerWrapper):
    def validate_buffers(self):
        count=8 if self.refinement_arm=='control' else 2
        if len(self.mod.blocks)!=count or len(self.mod.cls_blocks)!=2:raise ValueError('Native retained depth changed')
        if any(s is None or s.chunk_size!=64 or s.output.shape!=(8,16,32) for s in state_branches(self)):raise ValueError('Retained full State-EV changed')
        if self.refinement_arm!='control':
            if len(self.mod.macros)!=3 or self.mod.pair_embed.reference.out_dim!=104:raise ValueError('Three macros/five physical heads required')
            if len(self.mod.pair_embed.reference.embed.heads)!=5:raise ValueError('Unused pair heads retained')
            if any(m.P.shape!=(8,16,128) or m.T.shape!=(512,128) or m.steps!=2 for m in self.mod.macros):raise ValueError('Frozen macro width/schedule')
    def fixed_buffers(self):return {}
    def forward(self,points,features,vectors,mask):
        valid=validate_inputs(points,features,vectors,mask)
        if self.mod.trimmer.enabled and not self.training:
            expected=torch.arange(valid.shape[-1],device=valid.device)[None]<valid.sum(-1,keepdim=True)
            if not torch.equal(valid,expected):raise ValueError('Native evaluation trimming requires prefix mask')
        return super().forward(points,features,vectors,mask.bool())

def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
    mode={'candidate':'reciprocal','control':'control','one_sided':'one_sided','unanchored':'unanchored'}.get(architecture)
    if mode is None:raise ValueError('Unknown refinement architecture')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model=reference('state_layerwise',seed=seed,trim=trim,use_amp=False)
        if mode!='control':
            old=model.mod.pair_embed
            model.mod.blocks=nn.ModuleList(list(model.mod.blocks)[:2])
            for key,callback in list(model.mod.trimmer._forward_hooks.items()):
                if getattr(callback,'__self__',None) is old:del model.mod.trimmer._forward_hooks[key]
            model.mod.pair_embed=RefinementPairs(old,[b.attn for b in model.mod.blocks])
            model.mod.trimmer.register_forward_hook(model.mod.pair_embed.capture_mask)
            model.mod.macros=nn.ModuleList([RefinementMacro(i,seed=seed,checkpointed=checkpointed,mode=mode) for i in range(3)])
            model.mod.__class__=RefinementTransformer
    model.__class__=RefinementWrapper;model.refinement_arm=mode
    if sum(p.numel() for p in model.parameters())!=COUNTS.get(architecture,COUNTS['candidate']):raise ValueError('Refinement parameter count')
    if architecture=='candidate' and len(list(model.parameters()))!=147:raise ValueError('147 trainable tensors required')
    model.validate_buffers();return model

def inventory(model):return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in model.named_parameters()]
def deployment(arm='candidate'):return dict(architecture=arm,parameters=COUNTS[arm],science=SCIENCE)
def nonzero_clone(model,seed):
    with torch.no_grad():
        for i,state in enumerate(state_branches(model)):
            state.output.copy_(torch.randn(state.output.shape,generator=torch.Generator().manual_seed(seed+9000+i))*.02)
    return model
