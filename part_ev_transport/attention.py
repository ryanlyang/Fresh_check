"""Instance-local attention specialization; all three value paths share W."""
import torch
from torch.nn import functional as F
from .checkpointing import pure_checkpoint
from part_ev_message_study.model import MessageAttention
from . import native_attention as A
from .normalization import coordinate
from .observations import NATIVE,DENSE,record
from .precision import observe
from .scopes import scope

class TransportAttention(MessageAttention):
    def forward(self,query,key,value,key_padding_mask=None,need_weights=True,
            attn_mask=None,average_attn_weights=True,is_causal=False):
        if is_causal:raise ValueError('Causal transport is not this model')
        stem,valid=self._relation_stem,self._query_valid
        if stem is None or valid is None:raise ValueError('Missing native relations/valid mask')
        if stem.shape!=(query.shape[1],64,query.shape[0],query.shape[0]):raise ValueError('Trimmed relation shape differs')
        scores,p0,v=A.project(self.reference,query,key,value,key_padding_mask,attn_mask,valid)
        if self.transport_checkpointed and self.training and torch.is_grad_enabled():
            log_c,healthy=pure_checkpoint(self.transport,query,valid)
        else:log_c,healthy=self.transport(query,valid)
        if DENSE.get():
            from .oracles import dense_mix
            mixed,t,h=dense_mix(scores,p0,log_c,self.transport.gate,valid)
        else:
            mixed,t,h=coordinate(scores,p0,log_c,self.transport.gate,valid,
                chunk=self.transport_chunk,checkpointed=self.transport_checkpointed and self.training)
        healthy=healthy&h
        record(self.transport_index,p0,t,mixed,log_c.exp().masked_fill(~valid[:,None,:],0),self.transport.gate,valid)
        if NATIVE.get():mixed=p0.contiguous()  # Only a scoped numerical proof, not deployable config.
        observe('mixed_native',mixed)
        weights=A.dropout(mixed,self.reference)
        native=A.ordinary(weights,v,self.reference)
        with scope('ordinary_ev'):
            ev=torch.einsum('hod,bhid->bhio',self.edge_projection,
                torch.einsum('bhij,bdij->bhid',weights,stem))
        with scope('state_ev'):delta=self.state(weights,stem,query,valid)
        with scope('output'):
            joined=(ev+delta).permute(2,0,1,3).reshape(query.shape)
            extra=F.linear(joined,self.reference.out_proj.weight,bias=None)*valid.T.unsqueeze(-1).to(joined.dtype)
            out=native+extra
            # Nonfinite valid scores/budgets may never reach an optimizer commit.
            out=torch.where(healthy,out,torch.full_like(out,float('nan')))
        returned=weights.mean(1) if average_attn_weights else weights
        return out,returned if need_weights else None
