"""Two physical frame stages; native backbone and one-MHA arithmetic retained."""
from functools import partial
import hashlib
import importlib
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from part_ev_fullscale.model import reference_metadata
from part_ev_state_compare.model import build_model as reference_model
from part_ev_message_study.model import MessageAttention
from part_ev_state_speed.model import FastStateMessage
from .config import COUNTS,SCIENCE,PHYS,CLASSES
from .geometry import prepare
from .features import FrameStage
from .observations import observe,DIAGNOSTICS,record

ParticleTransformer=importlib.import_module('weaver.nn.model.ParticleTransformer').ParticleTransformer

class FrameAttention(MessageAttention):
    def bind_frame(self,bank,bundle):
        valid=self._query_valid
        if self._frame_bank is not None:raise ValueError('Stale frame binding')
        if (bundle.source!=self.frame_stage or valid is None or bank.shape!=(*valid.shape,valid.shape[1],32)
                or bank.dtype!=self.frame_bias.weight.dtype or bundle.valid.shape!=valid.shape):
            raise ValueError('Frame source/bank/mask shape or dtype changed')
        self._frame_bank=bank;self._frame_valid=bundle.valid;self._frame_active=bundle.active
        self._frame_health=bundle.healthy.all()&(valid==bundle.valid).all()

    def clear(self):
        super().clear();self._frame_bank=self._frame_valid=self._frame_active=self._frame_health=None

    def bias_chunk(self,bank,pair):
        with torch.profiler.record_function('frames.bias'),torch.autocast(bank.device.type,enabled=False):
            value=self.frame_bias(bank).tanh().masked_fill(~pair[:,:,:,None],0)
            observe(f'block{self.frame_index}.bias',value)
            return value.permute(0,3,1,2)

    def forward(self,query,key,value,key_padding_mask=None,need_weights=True,attn_mask=None,
                average_attn_weights=True,is_causal=False):
        stem,valid=self._relation_stem,self._query_valid;bank=self._frame_bank;active=self._frame_active
        if (stem is None or valid is None or bank is None or query is not key or key is not value
                or is_causal or attn_mask is None or attn_mask.dtype==torch.bool or self.disable_new
                or self.routing is not None or self.variance is not None
                or stem.shape!=(query.shape[1],64,query.shape[0],key.shape[0])):
            raise ValueError('Requires bound standard layerwise native self-attention and this frame stage')
        pieces=[];n=query.shape[0]
        for start in range(0,n,self.frame_chunk):
            stop=min(start+self.frame_chunk,n)
            pair=valid[:,start:stop,None]&valid[:,None,:]&active[:,None,None]
            args=(bank[:,start:stop],pair)
            pieces.append(checkpoint(self.bias_chunk,*args,use_reentrant=False,preserve_rng_state=True) if (
                self.frame_checkpointed and self.training and torch.is_grad_enabled()) else self.bias_chunk(*args))
        correction=torch.cat(pieces,2)
        merged=attn_mask+correction.reshape_as(attn_mask).to(attn_mask.dtype)
        with torch.profiler.record_function('frames.native_attention'):
            ordinary,weights=self.reference(query,key,value,key_padding_mask=key_padding_mask,
                need_weights=True,attn_mask=merged,average_attn_weights=False,is_causal=False)
        # Exactly the native EV and full-rank State-EV arithmetic/order.
        pooled=torch.einsum('bhij,bdij->bhid',weights,stem)
        ev=torch.einsum('hod,bhid->bhio',self.edge_projection,pooled)
        delta=self.state(weights,stem,query,valid)
        existing=ev+delta
        with torch.profiler.record_function('frames.value'),torch.autocast(bank.device.type,enabled=False):
            dtype=self.frame_output.dtype
            frame_pool=torch.einsum('bhij,bijd->bhid',weights.to(dtype),bank)
            frame=torch.einsum('hod,bhid->bhio',self.frame_output,frame_pool)
            observe(f'block{self.frame_index}.value',frame_pool,frame)
        joined=(existing+frame.to(existing.dtype)).permute(2,0,1,3).reshape(query.shape)
        extra=F.linear(joined,self.reference.out_proj.weight,bias=None)
        extra=extra*valid.T.unsqueeze(-1).to(extra.dtype)
        healthy=self._frame_health&torch.isfinite(correction).all()&torch.isfinite(frame).all()
        result=ordinary+extra
        if DIAGNOSTICS.get() is not None:
            with torch.no_grad():
                record(f'block{self.frame_index}',dict(bias_rms=float(correction.float().square().mean().sqrt()),
                    bias_saturation=float((correction.abs()>.95).float().mean()),
                    frame_value_rms=float(frame.float().square().mean().sqrt()),native_value_rms=float(existing.float().square().mean().sqrt())))
        returned=weights.mean(1) if average_attn_weights else weights
        return torch.where(healthy,result,torch.full_like(result,float('nan'))),returned if need_weights else None

class FramesTransformer(ParticleTransformer):
    def forward(self,x,v=None,mask=None,uu=None,uu_idx=None):
        if uu is not None or uu_idx is not None or self.for_inference or self.fc is None:raise ValueError('Complete standard ten-class native classifier required')
        try:
            with torch.no_grad():
                x,v,mask,_=self.trimmer(x,v,mask,None);valid=mask[:,0].bool();padding=~valid
            prepared=prepare(v,valid);healthy=prepared.healthy.all()
            with torch.autocast(x.device.type,enabled=self.use_amp):
                hidden=self.embed(x).masked_fill(~mask.permute(2,0,1),0)
                bias=self.pair_embed(v,None).view(-1,hidden.shape[0],hidden.shape[0])
                for index,block in enumerate(self.blocks):
                    hidden=block(hidden,padding_mask=padding,attn_mask=bias)
                    if index in (3,5):
                        name='after4' if index==3 else 'after6'
                        bank,bundle,flags=self.reference_frames[name](hidden.transpose(0,1),prepared);healthy=healthy&flags
                        for target in (index+1,index+2):self.blocks[target].attn.attention.bind_frame(bank,bundle)
                cls=self.cls_token.expand(1,hidden.shape[1],-1)
                for block in self.cls_blocks:cls=block(hidden,x_cls=cls,padding_mask=padding)
                logits=self.fc(self.norm(cls).squeeze(0))
                return torch.where(healthy,logits,torch.full_like(logits,float('nan')))
        finally:
            self.pair_embed.clear();self.blocks[-1].attn.attention.state.cache.clear()

def check_inputs(_model,values):
    if len(values)!=4:raise ValueError('Four standard inputs required')
    mask=values[3]
    if (mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[2]<=128 or mask.shape[0]<1
            or not bool(mask.bool().any(-1).all())
            or any(x.shape!=(mask.shape[0],c,mask.shape[2]) for x,c in zip(values,(2,17,4,1)))):
        raise ValueError('Aligned nonempty standard jets, max 128 particles required')

def build_model(arm='frames',*,seed=101,trim=True,use_amp=False,checkpointed=True,chunk=64):
    if arm not in COUNTS or type(chunk) is not int or not 1<=chunk<=128:raise ValueError('Unknown frames model or diagnostic chunk')
    reference_metadata();model=reference_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)
    if arm=='frames':
        if type(model.mod) is not ParticleTransformer:raise ValueError('Pinned native forward class changed')
        isolated=int.from_bytes(hashlib.sha256(f'{seed}:state-adaptive-reference-frames-v1'.encode()).digest()[:8],'little')&((1<<63)-1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(isolated)
            model.mod.reference_frames=nn.ModuleDict({name:FrameStage(name,chunk=chunk,checkpointed=checkpointed) for name in ('after4','after6')})
            for i in range(4,8):
                inner=model.mod.blocks[i].attn.attention
                if (type(inner) is not MessageAttention or type(inner.state) is not FastStateMessage
                        or inner.state.chunk_size!=64 or tuple(inner.state.output.shape)!=(8,16,32)):
                    raise ValueError('Full noncompact query-64 native State-EV required')
                inner.__class__=FrameAttention
                inner.frame_bias=nn.Linear(32,8);nn.init.zeros_(inner.frame_bias.weight);nn.init.zeros_(inner.frame_bias.bias)
                inner.frame_output=nn.Parameter(torch.zeros(8,16,32))
                inner.frame_stage='after4' if i<6 else 'after6';inner.frame_index=i
                inner.frame_chunk=chunk;inner.frame_checkpointed=checkpointed
                inner._frame_bank=inner._frame_valid=inner._frame_active=inner._frame_health=None
        model.mod.__class__=FramesTransformer
    model.study_architecture=arm;model.register_forward_pre_hook(check_inputs)
    if sum(p.numel() for p in model.parameters())!=COUNTS[arm]:raise ValueError('Frame capacity contract changed')
    inventory(model);return model

def head_key(name):return name.startswith('mod.reference_frames.') or '.frame_bias.' in name or name.endswith('.frame_output')

def inventory(model):
    entries=list(model.named_parameters(remove_duplicate=False))
    if len({id(p) for _,p in entries})!=len(entries):raise ValueError('Registered parameter aliases forbidden')
    if len({(p.device,p.untyped_storage().data_ptr()) for _,p in entries})!=len(entries):raise ValueError('Shared parameter storage forbidden')
    return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in entries]

def assert_clear(model):
    if getattr(model,'_state_pair_cache',None) is not None and model._state_pair_cache.stem is not None:raise ValueError('Live native pair cache at completed boundary')
    for block in model.mod.blocks:
        inner=block.attn.attention
        if block.attn._bias is not None or inner._relation_stem is not None or getattr(inner,'_frame_bank',None) is not None:
            raise ValueError('Bound native/frame views survived forward')

def deployment():
    return dict(schema='state_adaptive_reference_frames_deployment_v1',architecture='frames',science=SCIENCE,physics=PHYS,
        parameters=COUNTS['frames'],classes=CLASSES,whole_model=True,precision='fp32_with_fp64_physical_core',particle_limit=128,
        inputs=[dict(name=n,channels=c) for n,c in [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]])
