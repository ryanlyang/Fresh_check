"""Unchanged native attention; pure checkpointed coding FFN, native residual cast."""
import torch
from torch.utils.checkpoint import checkpoint
from weaver.nn.model.ParticleTransformer import Block
from .coding import CompetitiveCode
from .observations import ACTIVE
from .precision import scope

class SparseCodingBlock(Block):
    @classmethod
    def from_native(cls,block,*,index,checkpointed=True,mode='full'):
        if type(block) is not Block or block.ffn_dim!=512:raise ValueError('Pinned native block topology')
        coding=CompetitiveCode(block.fc1.weight,mode=mode)
        del block.fc1;del block.act
        block.coding=coding;block.code_index=index;block.checkpointed=checkpointed
        block.__class__=cls
        return block

    def ffn(self,residual,valid,observe=False):
        with torch.profiler.record_function('code.ffn'):
            u=self.pre_fc_norm(residual)
            if observe:c,raw=self.coding(u,valid,details=True)
            else:c=self.coding(u,valid)
            z=self.act_dropout(c)
            if self.post_fc_norm is not None:z=self.post_fc_norm(z)
            with scope('code.synthesis'),torch.profiler.record_function('code.synthesis'):update=self.fc2(z)
            update=torch.where(valid.T[...,None],update,0)
            update=self.dropout(update)
            if not observe:return update
            from .health import sampled
            return update,sampled(raw,valid,self.coding)

    def forward(self,x,x_cls=None,padding_mask=None,attn_mask=None):
        if x_cls is not None or padding_mask is None or padding_mask.dtype!=torch.bool:raise ValueError('Sparse particle block needs actual bool padding')
        valid=~padding_mask;residual=x
        with torch.profiler.record_function('code.native_attention'):
            x=self.pre_attn_norm(x)
            x=self.attn(x,x,x,key_padding_mask=padding_mask,attn_mask=attn_mask)[0]
            if self.c_attn is not None:
                n=x.size(0);x=x.view(n,-1,self.num_heads,self.head_dim)
                x=torch.einsum('tbhd,h->tbdh',x,self.c_attn).reshape(n,-1,self.embed_dim)
            if self.post_attn_norm is not None:x=self.post_attn_norm(x)
            x=self.dropout(x);x+=residual
        residual=x;observed=ACTIVE.get();observe=observed is not None
        if self.training and self.checkpointed and torch.is_grad_enabled():
            with torch.profiler.record_function('code.recompute'):
                result=checkpoint(self.ffn,residual,valid,observe,use_reentrant=False,preserve_rng_state=True)
        else:result=self.ffn(residual,valid,observe)
        if observe:
            update,row=result
            if str(self.code_index) in observed.setdefault('blocks',{}):raise ValueError('Duplicate coding observation/recompute side effect')
            from .health import detach_sample
            row=detach_sample(row)
            observed.setdefault('descriptive',{})[str(self.code_index)]=row.pop('descriptive')
            observed['blocks'][str(self.code_index)]=row
        else:update=result
        if self.w_resid is not None:residual=torch.mul(self.w_resid,residual)
        update+=residual
        return update
