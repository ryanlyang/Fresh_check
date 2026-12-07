"""Source-pinned native forward, unchanged all-eight backbone, late grammar head."""
import hashlib
import importlib
import torch
from torch import nn
from part_ev_fullscale.model import reference_metadata
from part_ev_state_compare.model import build_model as reference_model
from .config import COUNTS,SCIENCE,CLASSES
from .features import GrammarHead
from .async_tree import GeometryExecutor
from .observations import observe,record,DIAGNOSTICS

ParticleTransformer=importlib.import_module('weaver.nn.model.ParticleTransformer').ParticleTransformer

class GrammarTransformer(ParticleTransformer):
    def forward(self,x,v=None,mask=None,uu=None,uu_idx=None):
        handle=None
        if uu is not None or uu_idx is not None or self.for_inference or self.fc is None:raise ValueError('Standard full classifier only')
        try:
            with torch.no_grad():
                x,v,mask,_=self.trimmer(x,v,mask,None);padding=~mask[:,0].bool()
                handle=self.geometry_executor.start(v,mask)
            with torch.autocast(x.device.type,enabled=self.use_amp):
                hidden=self.embed(x).masked_fill(~mask.permute(2,0,1),0)
                bias=self.pair_embed(v,None).view(-1,hidden.shape[0],hidden.shape[0])
                for block in self.blocks:hidden=block(hidden,padding_mask=padding,attn_mask=bias)
                cls=self.cls_token.expand(1,hidden.shape[1],-1)
                for block in self.cls_blocks:cls=block(hidden,x_cls=cls,padding_mask=padding)
                z=self.norm(cls).squeeze(0);logits=self.fc(z)
                tree=handle.join();delta=self.shower_grammar(hidden.transpose(0,1),z,tree)
            with torch.autocast(x.device.type,enabled=False):
                result=logits.float()+delta;observe('addition',result)
                if DIAGNOSTICS.get() is not None:
                    record('native_logit_rms',float(logits.detach().float().square().mean().sqrt()))
                    record('geometry',dict(self.geometry_executor.last_stats))
                return result
        finally:
            try:
                if handle is not None:handle.close()
            finally:
                self.pair_embed.clear();self.blocks[-1].attn.attention.state.cache.clear()

def check_inputs(_model,values):
    if len(values)!=4:raise ValueError('Four aligned standard inputs required')
    mask=values[3]
    if (mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[2]<=128 or not 1<=mask.shape[0]<=512
            or not bool(mask.bool().any(-1).all())
            or any(x.shape!=(mask.shape[0],c,mask.shape[2]) for x,c in zip(values,(2,17,4,1)))):
        raise ValueError('Every jet requires 1..128 aligned particles')

def build_model(arm='grammar',*,seed=101,trim=True,use_amp=False,checkpointed=True,backend=None,**probes):
    if arm not in COUNTS:raise ValueError('Unknown grammar arm')
    reference_metadata();model=reference_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)
    if arm=='grammar':
        from .backend import ACTIVE_BACKEND
        backend=backend if backend is not None else ACTIVE_BACKEND.get()
        if backend is None:raise ValueError('Explicit admitted C++ backend required; no automatic oracle fallback')
        stage_seed=int.from_bytes(hashlib.sha256(f'{seed}:latent-shower-grammar-v1'.encode()).digest()[:8],'little')&((1<<63)-1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stage_seed);head=GrammarHead()
        model.mod.shower_grammar=head;model.mod.geometry_executor=GeometryExecutor(backend)
        if type(model.mod) is not ParticleTransformer:raise ValueError('Native source wrapper changed')
        model.mod.__class__=GrammarTransformer
    model.study_architecture=arm;model.register_forward_pre_hook(check_inputs)
    if sum(p.numel() for p in model.parameters())!=COUNTS[arm]:raise ValueError('Grammar capacity contract changed')
    inventory(model);return model

def head_key(name):return name.startswith('mod.shower_grammar.')

def inventory(model):
    entries=list(model.named_parameters(remove_duplicate=False))
    if len({id(p) for _,p in entries})!=len(entries):raise ValueError('Parameter alias forbidden')
    return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in entries]

def deployment():
    return dict(schema='latent_shower_grammar_deployment_v1',architecture='grammar',parameters=COUNTS['grammar'],science=SCIENCE,
        classes=CLASSES,whole_model=True,precision='fp32',particle_limit=128,backend='required_frozen_cabi_v1',
        inputs=[dict(name=n,channels=c) for n,c in [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]])
