"""Six native interaction heads and two centered Cayley value heads."""
from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .transport import action
from .observations import ACTIVE
from .precision import scope

class MixedAttention(nn.Module):
    def __init__(self,old,*,index,checkpointed=True,mode='cayley'):
        super().__init__();native=old.reference
        self.reference=nn.Module()
        rows=torch.cat((torch.arange(96),torch.arange(128,224),torch.arange(256,384)))
        weight=native.in_proj_weight.detach()[rows].clone();bias=native.in_proj_bias.detach()[rows].clone()
        weight[-32:]*=.5;bias[-32:]*=.5
        self.reference.in_proj_weight=nn.Parameter(weight);self.reference.in_proj_bias=nn.Parameter(bias)
        self.reference.out_proj=native.out_proj
        self.edge_projection=nn.Parameter(old.edge_projection[:6].detach().clone())
        self.state=old.state;self.state.output=nn.Parameter(self.state.output[:6].detach().clone())
        if mode!='identity':
            rows=torch.cat((torch.arange(96,104),torch.arange(112,120),torch.arange(224,232),torch.arange(240,248)))
            self.rotating_qk=deepcopy(native.out_proj)
            self.rotating_qk.weight=nn.Parameter(native.in_proj_weight.detach()[rows].clone())
            self.rotating_qk.register_parameter('bias',None);self.rotating_qk.out_features=32
            self.theta=nn.Parameter(torch.full((2,),-math.log(2),dtype=torch.float64).to(weight.dtype))
        self.embed_dim=128;self.num_heads=6;self.head_dim=16;self.dropout=native.dropout
        self.index=index;self.checkpointed=checkpointed;self.mode=mode
        self._relation_stem=self._query_valid=None

    def bind(self,stem,valid):self._relation_stem,self._query_valid=stem,valid
    def clear(self):self._relation_stem=self._query_valid=None

    def core(self,q,k,v,valid,theta,observe):
        return action(q,k,v,valid,theta,mode=self.mode,details=observe)

    def diagnostic(self,*args,**kwargs):
        """Return six actual distributions and separate transport/value witnesses."""
        return self.forward(*args,diagnostic=True,**kwargs)

    def forward(self,query,key,value,key_padding_mask=None,need_weights=True,attn_mask=None,average_attn_weights=True,is_causal=False,*,diagnostic=False):
        if query is not key or key is not value or is_causal:raise ValueError('Noncausal self-attention only')
        valid=self._query_valid;stem=self._relation_stem;n,b,_=query.shape
        if valid is None or stem is None or valid.shape!=(b,n) or stem.shape!=(b,64,n,n):raise ValueError('Unbound hybrid pair context')
        mask=F._canonical_mask(key_padding_mask,'key_padding_mask',F._none_or_dtype(attn_mask),'attn_mask',query.dtype)
        if mask is None or not torch.equal(torch.isneginf(mask),~valid) or bool((mask[valid]!=0).any()):raise ValueError('Native key-padding semantics changed')
        if attn_mask is None or attn_mask.shape!=(b*6,n,n):raise ValueError('Six physical biases required')
        x=torch.where(valid.T[...,None],query,0)
        with scope('mixed.projection'):
            packed=F.linear(x,self.reference.in_proj_weight,self.reference.in_proj_bias)
            q,k,v=packed.split((96,96,128),-1)
            q,k=[t.reshape(n,b,6,16).permute(1,2,0,3).reshape(b*6,n,16) for t in (q,k)]
            v=v.reshape(n,b,8,16).permute(1,2,0,3)
            if self.mode!='identity':rq,rk=self.rotating_qk(x).split(16,-1)
        full_mask=attn_mask+mask[:,None,None,:].expand(-1,6,n,-1).reshape(b*6,n,n)
        with torch.profiler.record_function('mixed.conventional'):
            scores=torch.baddbmm(full_mask,q*math.sqrt(1/16),k.transpose(1,2))
            weights=F.dropout(scores.softmax(-1),p=self.dropout,training=self.training).reshape(b,6,n,n)
            ordinary=torch.bmm(weights.reshape(b*6,n,n),v[:,:6].reshape(b*6,n,16)).reshape(b,6,n,16)
        operator=None
        if self.mode=='identity':rotated=torch.where(valid[:,None,:,None],v[:,6:],0)
        else:
            rq,rk=[t.reshape(n,b,2,8).permute(1,2,0,3) for t in (rq,rk)]
            observe=ACTIVE.get() is not None or diagnostic
            if self.training and self.checkpointed and torch.is_grad_enabled():
                with torch.profiler.record_function('cayley.recompute'):
                    result=checkpoint(self.core,rq,rk,v[:,6:],valid,self.theta,observe,use_reentrant=False,preserve_rng_state=False)
            else:result=self.core(rq,rk,v[:,6:],valid,self.theta,observe)
            if observe:
                rotated,raw=result;operator=raw
                from .health import observe as publish
                publish(self.index,raw)
            else:rotated=result
        with scope('mixed.output'):
            heads=torch.cat((ordinary,rotated.to(ordinary.dtype)),1).permute(2,0,1,3).reshape(n,b,128)
            ordinary=F.linear(heads,self.reference.out_proj.weight,self.reference.out_proj.bias)
        with torch.profiler.record_function('mixed.pair_messages'):
            pooled=torch.einsum('bhij,bdij->bhid',weights,stem)
            ev=torch.einsum('hod,bhid->bhio',self.edge_projection,pooled)
            with torch.profiler.record_function('mixed.state_ev'):state=self.state(weights,stem,query,valid)
            messages=torch.cat((ev+state,ev.new_zeros((b,2,n,16))),1).permute(2,0,1,3).reshape(n,b,128)
            with scope('mixed.output'):extra=F.linear(messages,self.reference.out_proj.weight,None)
            extra=torch.where(valid.T[...,None],extra,0)
        diagnostics=dict(conventional_weights=weights,operator=operator,operator_mode=self.mode,
            rotating_values=rotated,pair_value_heads=ev,state_value_heads=state,
            extra_joined_heads=messages) if diagnostic else None
        return ordinary+extra,diagnostics
