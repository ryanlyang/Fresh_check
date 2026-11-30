"""Explicit source-pinned last-block specialization; no mutable readout capture."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from weaver.nn.model.ParticleTransformer import ParticleTransformer
from part_ev_state_compare.model import build_model as reference_model
from part_ev_fullscale.model import reference_metadata
from part_ev_message_study.model import normalize,chunk_call
from .config import COUNTS,SCIENCE,CLASSES
from .decoder import HypothesisHead
from .pooling import PairSource,pool
from .scopes import scope
from .observations import record

def native_state_tile(weights,pairs,p,q,valid,edge_weight,output):
    p,q=p[:,:,None],q[:,None]
    r=F.gelu(normalize(F.linear(pairs,edge_weight)+p+q+p*q)).masked_fill(~valid[...,None],0)
    summary=torch.einsum('bhij,bijr->bhir',weights,r)
    return torch.einsum('hor,bhir->bhio',output,summary)

def final_attention(block,query,padding):
    outer,attention=block.attn,block.attn.attention
    stem,valid=attention._relation_stem,attention._query_valid
    if stem is None or valid is None or outer._bias is None: raise ValueError('Missing native pair binding')
    ordinary,weights=attention.reference(query,query,query,key_padding_mask=padding,
        need_weights=True,attn_mask=outer._bias,average_attn_weights=False,is_causal=False)
    ev=torch.einsum('hod,bhid->bhio',attention.edge_projection,
        torch.einsum('bhij,bdij->bhid',weights,stem))
    state=attention.state;pairs=state.cache.get(stem)
    entering=normalize(query.transpose(0,1))
    p,q=state.receiver(entering),state.sender(entering)
    pieces=[];n=query.shape[0]
    for start in range(0,n,64):
        stop=min(start+64,n)
        args=(weights[:,:,start:stop],pairs[:,start:stop],p[:,start:stop],q,
            valid[:,start:stop,None]&valid[:,None,:],state.edge.weight,state.output)
        pieces.append(chunk_call(state,native_state_tile,*args))
    message=(ev+torch.cat(pieces,2)).permute(2,0,1,3).reshape(query.shape)
    extra=F.linear(message,attention.reference.out_proj.weight,bias=None)*valid.T.unsqueeze(-1)
    return ordinary+extra,PairSource(pairs,p,q,valid)

def final_block(block,x,padding):
    residual=x
    x,source=final_attention(block,block.pre_attn_norm(x),padding)
    if block.c_attn is not None:
        length=x.size(0)
        x=x.view(length,-1,block.num_heads,block.head_dim)
        x=torch.einsum('tbhd,h->tbdh',x,block.c_attn).reshape(length,-1,block.embed_dim)
    if block.post_attn_norm is not None:x=block.post_attn_norm(x)
    x=block.dropout(x);x+=residual;residual=x
    x=block.act(block.fc1(block.pre_fc_norm(x)));x=block.act_dropout(x)
    if block.post_fc_norm is not None:x=block.post_fc_norm(x)
    x=block.dropout(block.fc2(x))
    if block.w_resid is not None:residual=torch.mul(block.w_resid,residual)
    x+=residual
    return x,source

class HypothesisTransformer(ParticleTransformer):
    def pair_pool(self,source,a,b):
        return pool(source,a,b,self.blocks[-1].attn.attention.state.edge.weight,
            self.class_hypothesis.pair_value.weight,chunk=self.hypothesis_chunk,
            checkpointed=self.hypothesis_checkpointed)

    def forward_details(self,x,v=None,mask=None,uu=None,uu_idx=None):
        if uu is not None or uu_idx is not None or self.for_inference or self.fc is None:
            raise ValueError('Only standard-relations complete ten-class logits are supported')
        try:
            with torch.no_grad():
                x,v,mask,_=self.trimmer(x,v,mask,None)
                valid=mask[:,0].bool();padding=~valid
            with torch.autocast(x.device.type,enabled=self.use_amp):
                with scope('native'):
                    hidden=self.embed(x).masked_fill(~mask.permute(2,0,1),0)
                    bias=self.pair_embed(v,None)
                    for block in self.blocks[:-1]:hidden=block(hidden,padding_mask=padding,attn_mask=bias)
                    hidden,source=final_block(self.blocks[-1],hidden,padding)
                    cls=self.cls_token.expand(1,hidden.shape[1],-1)
                    for block in self.cls_blocks:cls=block(hidden,x_cls=cls,padding_mask=padding)
                    context=self.norm(cls).squeeze(0);native=self.fc(context)
                head=self.class_hypothesis
                queries,a,b=head.decode(hidden.transpose(0,1),context,valid)
                g,z,healthy=self.pair_pool(source,a,b)
                with scope('scorer'):delta=head.score(context,queries,g,z)
                dtype=torch.float64 if native.dtype==torch.float64 else torch.float32
                logits=native.to(dtype)+delta
                record(native,delta,a,b,z)
                healthy=healthy&torch.isfinite(queries).all()&torch.isfinite(delta).all()
                logits=torch.where(healthy,logits,torch.full_like(logits,float('nan')))
                return logits,(context,hidden,source,queries,a,b,g,z,delta,healthy)
        finally:
            self.pair_embed.clear()
            self.blocks[-1].attn.attention.state.cache.clear()

    def forward(self,x,v=None,mask=None,uu=None,uu_idx=None):
        return self.forward_details(x,v,mask,uu,uu_idx)[0]

def check_inputs(_model,inputs):
    mask=inputs[3]
    if mask.ndim!=3 or mask.shape[0]<1 or mask.shape[1]!=1 or not 1<=mask.shape[-1]<=128 or not mask.bool().any(-1).all():
        raise ValueError('Every jet requires 1..128 valid constituents')

def build_model(architecture='hypothesis',*,seed=101,trim=True,use_amp=False,checkpointed=True,chunk=64):
    if architecture not in COUNTS:raise ValueError('Unknown class-hypothesis arm')
    if type(chunk) is not int or chunk<1:raise ValueError('Positive receiver chunk required')
    reference_metadata()
    model=reference_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)
    if architecture=='hypothesis':
        if type(model.mod) is not ParticleTransformer:raise ValueError('Pinned native transformer changed')
        isolated=int.from_bytes(hashlib.sha256(f'{seed}:class-hypothesis-v1'.encode()).digest()[:8],'little')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(isolated&((1<<63)-1))
            model.mod.class_hypothesis=HypothesisHead()
        model.mod.hypothesis_chunk=chunk;model.mod.hypothesis_checkpointed=checkpointed
        model.mod.__class__=HypothesisTransformer
    model.register_forward_pre_hook(check_inputs)
    model.study_architecture=architecture
    if sum(p.numel() for p in model.parameters())!=COUNTS[architecture]:raise ValueError('Parameter contract changed')
    return model

def inventory(model):
    result={n:dict(shape=list(p.shape),parameters=p.numel()) for n,p in model.named_parameters()}
    if len(list(model.named_parameters(remove_duplicate=False)))!=len(result):raise ValueError('Parameter aliases forbidden')
    return result

def head_key(name):return name.startswith('mod.class_hypothesis.')

def deployment(arm):
    if arm not in COUNTS:raise ValueError('Unknown deployment arm')
    return dict(schema='class_hypothesis_deployment_v1',architecture=arm,parameters=COUNTS[arm],
        native='full_noncompact_state_layerwise_width32_query64',classes=CLASSES,
        hypothesis=SCIENCE if arm=='hypothesis' else None,
        inputs=[dict(name=n,channels=c) for n,c in
            [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]],
        particle_limit=128,precision='fp32',whole_model=True)
