"""Instance-local native forward; native blocks and their names remain untouched."""
import torch
from weaver.nn.model.ParticleTransformer import ParticleTransformer
from .native import build_native
from .config import COUNTS,SCIENCE
from .routing import DepthRouting,native_change
from .scopes import scope

class RoutingTransformer(ParticleTransformer):
    def encode_source(self,delta,group,valid):
        return self.depth_routing.encode(delta,group,valid,checkpointed=self.routing_checkpointed)

    def route_input(self,site,hidden,valid,bank):
        return self.depth_routing.route(site,hidden,valid,bank,checkpointed=self.routing_checkpointed)

    def forward(self,x,v=None,mask=None,uu=None,uu_idx=None):
        if uu is not None or uu_idx is not None or self.for_inference or self.fc is None or v is None:
            raise ValueError('Only standard-relations complete ten-class logits supported')
        try:
            with torch.no_grad():
                x,v,mask,_=self.trimmer(x,v,mask,None)
                valid=mask[:,0].bool();padding=~valid
            with torch.autocast(x.device.type,enabled=self.use_amp):
                with scope('native'):
                    hidden=self.embed(x).masked_fill(~mask.permute(2,0,1),0)
                    bias=self.pair_embed(v,None).view(-1,v.size(-1),v.size(-1))
                bank=();unfinished=None;health=valid.any(-1).all()
                for site,block in enumerate(self.blocks,1):
                    actual=hidden
                    if site>=3:
                        actual,ok=self.route_input(site,hidden,valid,bank)
                        health=health&ok
                    with scope('native'):hidden=block(actual,padding_mask=padding,attn_mask=bias)
                    if site<=6:
                        with scope('delta'):
                            change=native_change(actual,hidden,valid)
                            health=health&torch.isfinite(change).all()
                            unfinished=change if site%2 else unfinished+change
                        if site%2==0:
                            entry,ok=self.encode_source(unfinished,site//2-1,valid)
                            bank=(*bank,entry);unfinished=None;health=health&ok
                with scope('native'):
                    cls=self.cls_token.expand(1,hidden.shape[1],-1)
                    for block in self.cls_blocks:cls=block(hidden,x_cls=cls,padding_mask=padding)
                    logits=self.fc(self.norm(cls).squeeze(0))
                return torch.where(health,logits,torch.full_like(logits,float('nan')))
        finally:
            self.pair_embed.clear()

def build_model(architecture='routing',*,seed=101,trim=True,use_amp=False,checkpointed=True):
    if architecture not in COUNTS:raise ValueError('Unknown depth routing arm')
    model=build_native(seed=seed,trim=trim,use_amp=use_amp)
    if architecture=='routing':
        if type(model.mod) is not ParticleTransformer:raise ValueError('Pinned native type changed')
        model.mod.depth_routing=DepthRouting(seed)
        model.mod.routing_checkpointed=checkpointed
        model.mod.__class__=RoutingTransformer
    if sum(p.numel() for p in model.parameters())!=COUNTS[architecture]:
        raise ValueError('Depth routing parameter inventory changed')
    ids=[id(p) for _,p in model.named_parameters(remove_duplicate=False)]
    if len(ids)!=len(set(ids)):raise ValueError('Parameter registered under more than one owner')
    return model

def inventory(model):
    return {n:dict(shape=list(p.shape),parameters=p.numel()) for n,p in model.named_parameters()}

def deployment(arm):
    return dict(architecture=arm,parameters=COUNTS[arm],native='state_layerwise',
                science=SCIENCE if arm=='routing' else None,whole_model=True)
