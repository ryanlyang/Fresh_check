"""Source-pinned native forward with one pure H6 stage and residual logits."""
import hashlib
import importlib
import torch
from part_ev_fullscale.model import reference_metadata
from part_ev_state_compare.model import build_model as reference_model
from .head import OriginHead
from .config import COUNTS,SCIENCE,CLASSES

ParticleTransformer=importlib.import_module('weaver.nn.model.ParticleTransformer').ParticleTransformer


class OriginTransformer(ParticleTransformer):
    def forward(self,x,v=None,mask=None,uu=None,uu_idx=None):
        if uu is not None or uu_idx is not None or self.for_inference or self.fc is None:
            raise ValueError('Only complete standard-relations ten-class logits supported')
        try:
            with torch.no_grad():
                x,v,mask,_=self.trimmer(x,v,mask,None)
                valid=mask[:,0].bool();padding=~valid
            with torch.autocast(x.device.type,enabled=self.use_amp):
                with torch.profiler.record_function('native'):
                    hidden=self.embed(x).masked_fill(~mask.permute(2,0,1),0)
                    bias=self.pair_embed(v,None).view(-1,hidden.shape[0],hidden.shape[0])
                    for index,block in enumerate(self.blocks):
                        hidden=block(hidden,padding_mask=padding,attn_mask=bias)
                        if index==5:
                            delta,global_features,gate=self.origin_tracking(hidden.transpose(0,1),x,v,valid)
                            hidden=hidden+delta.transpose(0,1).to(hidden.dtype)
                    cls=self.cls_token.expand(1,hidden.shape[1],-1)
                    for block in self.cls_blocks:cls=block(hidden,x_cls=cls,padding_mask=padding)
                    context=self.norm(cls).squeeze(0);native=self.fc(context)
            return native.float()+self.origin_tracking.classify(context,global_features,gate)
        finally:
            self.pair_embed.clear()
            self.blocks[-1].attn.attention.state.cache.clear()


def check_inputs(_model,inputs):
    if len(inputs)!=4:raise ValueError('Expected four standard inputs')
    points,features,vectors,mask=inputs
    if (mask.ndim!=3 or mask.shape[1]!=1 or mask.shape[0]<1 or not 1<=mask.shape[2]<=128
            or not bool(mask.bool().any(-1).all())
            or any(a.shape!=(mask.shape[0],c,mask.shape[2]) for a,c in
                ((points,2),(features,17),(vectors,4)))):
        raise ValueError('Every jet requires aligned standard inputs and 1..128 particles')


def build_model(arm='tracking',*,seed=101,trim=True,use_amp=False,checkpointed=True):
    """Declared-geometry classifier; operational access requires substantive evidence."""
    if arm not in COUNTS:raise ValueError('Unknown common-origin arm')
    reference_metadata();model=reference_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)
    if arm=='tracking':
        if type(model.mod) is not ParticleTransformer:raise ValueError('Audited native transformer changed')
        key=int.from_bytes(hashlib.sha256(f'{seed}:common-origin-head-v1'.encode()).digest()[:8],'little')%(2**63-1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(key)
            model.mod.origin_tracking=OriginHead(checkpointed=checkpointed)
        model.mod.__class__=OriginTransformer
    model.register_forward_pre_hook(check_inputs);model.study_architecture=arm
    if sum(p.numel() for p in model.parameters())!=COUNTS[arm]:raise ValueError('Common-origin parameter count changed')
    inventory(model);return model


def inventory(model):
    entries=list(model.named_parameters(remove_duplicate=False))
    if len({id(p) for _,p in entries})!=len(entries):raise ValueError('Parameter aliases forbidden')
    return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in entries]


def head_key(name):return name.startswith('mod.origin_tracking.')


def deployment():
    from .audit import CONTRACT_SHA256
    return dict(schema='declared_origin_deployment_v2',architecture='tracking',
        parameters=COUNTS['tracking'],science=SCIENCE,classes=CLASSES,whole_model=True,
        measurement_contract_sha256=CONTRACT_SHA256,observation_model=SCIENCE['geometry_profile'],
        historical_delphes_tag=None,dataset_geometry_certified=False,
        classifier_admission_required=True,particle_limit=128,precision='native_fp32_geometry_fp64',
        inputs=[dict(name=n,channels=c) for n,c in
                [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]])
