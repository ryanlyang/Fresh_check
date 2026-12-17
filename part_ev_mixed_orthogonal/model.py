"""Fresh mixed head backbone; unchanged native Transformer/Block/FFN/class forwards."""
import torch
from part_ev_fullscale.model import ParticleTransformerWrapper
from part_ev_state_compare.model import build_model as reference,state_branches
from .attention import MixedAttention
from .pairs import HybridPairs
from .config import COUNTS,SCIENCE

def validate_inputs(points,features,vectors,mask):
    if mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[-1]<=128:raise ValueError('Native mask/capacity')
    b,_,n=mask.shape
    if any(t.shape!=(b,c,n) for t,c in zip((points,features,vectors),(2,17,4))):raise ValueError('Native tensor shapes')
    if mask.dtype!=torch.bool and not bool((mask.isfinite()&((mask==0)|(mask==1))).all()):raise ValueError('Finite binary mask required')
    valid=mask[:,0].bool()
    if not bool(valid.any(-1).all()):raise ValueError('Empty jet')
    if any(not bool(t.isfinite().all()) for t in (points,features,vectors)):raise FloatingPointError('Native wrapped slots must remain finite')
    return valid

class MixedWrapper(ParticleTransformerWrapper):
    def validate_buffers(self):
        if len(self.mod.blocks)!=8 or len(self.mod.cls_blocks)!=2:raise ValueError('Native depth changed')
        expected=(8,8,8,8,6,6,6,6) if self.mixed_arm!='control' else (8,)*8
        for i,(state,h) in enumerate(zip(state_branches(self),expected)):
            if state is None or state.chunk_size!=64 or state.output.shape!=(h,16,32):raise ValueError('Retained State topology changed')
            if self.mixed_arm!='control' and i>=4:
                a=self.mod.blocks[i].attn.attention
                if not isinstance(a,MixedAttention) or a.mode!=self.mixed_arm:raise ValueError('Hybrid topology/control changed')
                if (a.reference.in_proj_weight.shape!=(320,128) or a.reference.in_proj_bias.shape!=(320,)
                        or a.edge_projection.shape!=(6,16,64) or a.reference.out_proj.weight.shape!=(128,128)):
                    raise ValueError('Sliced native projection/value topology changed')
                if a.mode!='identity' and (a.rotating_qk.weight.shape!=(32,128) or a.rotating_qk.bias is not None or a.theta.shape!=(2,)):
                    raise ValueError('Two rank-eight bias-free factor projections/strengths required')
        if self.mixed_arm!='control' and (self.mod.pair_embed.reference.out_dim!=120
                or [h[0].out_channels for h in self.mod.pair_embed.reference.embed.heads]!=[8]*4+[6]*4):raise ValueError('Hybrid physical-head offsets changed')
        if any(b.ffn_dim!=512 for b in self.mod.blocks):raise ValueError('Native FFNs changed')
    def fixed_buffers(self):return {}
    def forward(self,points,features,vectors,mask):
        valid=validate_inputs(points,features,vectors,mask)
        if self.mod.trimmer.enabled and not self.training:
            expected=torch.arange(valid.shape[-1],device=valid.device)[None]<valid.sum(-1,keepdim=True)
            if not torch.equal(valid,expected):raise ValueError('Native evaluation trimming requires prefix-valid mask')
        return super().forward(points,features,vectors,mask.bool())

def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
    mode={'candidate':'cayley','damped':'damped','signed':'signed','identity':'identity','control':'control'}.get(architecture)
    if mode is None:raise ValueError('Unknown mixed architecture')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model=reference('state_layerwise',seed=seed,trim=trim,use_amp=False)
        if mode!='control':
            old=model.mod.pair_embed
            for i in range(4,8):model.mod.blocks[i].attn.attention=MixedAttention(model.mod.blocks[i].attn.attention,index=i,checkpointed=checkpointed,mode=mode)
            for key,callback in list(model.mod.trimmer._forward_hooks.items()):
                if getattr(callback,'__self__',None) is old:del model.mod.trimmer._forward_hooks[key]
            model.mod.pair_embed=HybridPairs(old,[b.attn for b in model.mod.blocks])
            model.mod.trimmer.register_forward_hook(model.mod.pair_embed.capture_mask)
    model.__class__=MixedWrapper;model.mixed_arm=mode
    expected=COUNTS.get(architecture,2281614 if mode=='identity' else COUNTS['candidate'])
    if sum(p.numel() for p in model.parameters())!=expected:raise ValueError('Mixed parameter inventory')
    if architecture=='candidate' and len(list(model.parameters()))!=293:raise ValueError('293 candidate tensors required')
    model.validate_buffers();return model

def inventory(model):return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in model.named_parameters()]
def deployment(arm='candidate'):return dict(architecture=arm,parameters=COUNTS[arm],science=SCIENCE)
def nonzero_clone(model,seed):
    generator=torch.Generator().manual_seed(seed+9000)
    with torch.no_grad():
        for state in state_branches(model):state.output.copy_(torch.randn(state.output.shape,generator=generator)*.02)
    return model
