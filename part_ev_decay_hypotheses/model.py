"""Explicit single native forward plus complete decay-hypothesis readout."""
import hashlib
import inspect
import torch
from weaver.nn.model.ParticleTransformer import ParticleTransformer
from part_ev_fullscale.model import reference_metadata
from .native import build_native
from .head import DecayHead
from .config import COUNTS,SCIENCE,CLASSES
from .scopes import scope
from .observations import record

def source_identity():
    return dict(native_forward_sha256=hashlib.sha256(inspect.getsource(ParticleTransformer.forward).encode()).hexdigest(),
        integration='one_native_trim_all8_blocks_all2_class_blocks_v1')

class DecayTransformer(ParticleTransformer):
    def forward_details(self,x,v=None,mask=None,uu=None,uu_idx=None):
        if v is None or mask is None or uu is not None or uu_idx is not None or self.for_inference or self.fc is None:
            raise ValueError('Complete standard-relations jet logits only; physical vectors required')
        try:
            with torch.no_grad():
                x,v,mask,_=self.trimmer(x,v,mask,None)
                valid=mask[:,0].bool();padding=~valid
            with torch.autocast(x.device.type,enabled=self.use_amp):
                with scope('native'):
                    hidden=self.embed(x).masked_fill(~mask.permute(2,0,1),0)
                    bias=self.pair_embed(v,None)
                    for block in self.blocks:hidden=block(hidden,padding_mask=padding,attn_mask=bias)
                    cls=self.cls_token.expand(1,hidden.shape[1],-1)
                    for block in self.cls_blocks:cls=block(hidden,x_cls=cls,padding_mask=padding)
                    z=self.norm(cls).squeeze(0);native=self.fc(z)
                source=hidden.transpose(0,1);p=v.transpose(1,2)
                correction,details=self.decay_hypotheses.forward_details(source,z,p,valid)
                dtype=torch.float64 if native.dtype==torch.float64 else torch.float32
                logits=native.to(dtype)+correction
                views,g,probability,healthy=details
                record(native,correction,views,g,probability)
                logits=torch.where(healthy,logits,torch.full_like(logits,float('nan')))
                return logits,(source,z,p,valid,correction,*details)
        finally:
            self.pair_embed.clear();self.blocks[-1].attn.attention.state.cache.clear()
    def forward(self,x,v=None,mask=None,uu=None,uu_idx=None):return self.forward_details(x,v,mask,uu,uu_idx)[0]

def check_inputs(model,inputs):
    if len(inputs)!=4:raise ValueError('Four native jet inputs required')
    mask=inputs[3]
    if (mask.ndim!=3 or mask.shape[1]!=1 or mask.shape[0]<1 or not 1<=mask.shape[2]<=128
            or not bool(torch.isfinite(mask).all()&((mask==0)|(mask==1)).all()&mask.bool().any(-1).all())):
        raise ValueError('Every jet requires finite binary mask and 1..128 valid particles')

def build_model(architecture='decay',*,seed=101,trim=True,use_amp=False,checkpointed=True,chunk=32):
    if architecture not in COUNTS or type(chunk) is not int or chunk<1 or chunk>105:raise ValueError('Unknown decay arm/chunk')
    reference_metadata();model=build_native(seed=seed,trim=trim,use_amp=use_amp)
    if architecture=='decay':
        if type(model.mod) is not ParticleTransformer:raise ValueError('Pinned native transformer changed')
        isolated=int.from_bytes(hashlib.sha256(f'{seed}:explicit-decay-hypotheses-v1'.encode()).digest()[:8],'little')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(isolated&((1<<63)-1))
            model.mod.decay_hypotheses=DecayHead(checkpointed=checkpointed,chunk=chunk)
        model.mod.__class__=DecayTransformer
    model.study_architecture=architecture;model.register_forward_pre_hook(check_inputs)
    if sum(p.numel() for p in model.parameters())!=COUNTS[architecture]:raise ValueError('Decay parameter contract changed')
    inventory(model);return model

def inventory(model):
    result={n:dict(shape=list(p.shape),parameters=p.numel()) for n,p in model.named_parameters()}
    if len(list(model.named_parameters(remove_duplicate=False)))!=len(result):raise ValueError('Parameter aliases forbidden')
    return result
def head_key(name):return name.startswith('mod.decay_hypotheses.')
def deployment(arm):
    if arm not in COUNTS:raise ValueError('Unknown deployment')
    return dict(schema='decay_hypotheses_deployment_v1',architecture=arm,parameters=COUNTS[arm],
        native='full_noncompact_state_layerwise_width32_query64',classes=CLASSES,
        decay_hypotheses=SCIENCE if arm=='decay' else None,
        inputs=[dict(name=n,channels=c) for n,c in [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]],
        particle_limit=128,precision='fp32_neural_fp64_physical' if arm=='decay' else 'fp32',whole_model=True)
