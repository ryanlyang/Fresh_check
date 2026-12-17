"""Native pair geometry/padded BN with two attention and three energy heads."""
import torch
from torch import nn

class RefinementPairs(nn.Module):
    def __init__(self,old,attentions):
        super().__init__();self.reference=old.reference
        self.reference.embed.heads=nn.ModuleList(list(self.reference.embed.heads)[:5]);self.reference.out_dim=104
        object.__setattr__(self,'_attentions',tuple(attentions));self._trimmed_mask=None;self.macro_biases=None
    def capture_mask(self,module,inputs,output):self._trimmed_mask=output[2]
    def clear(self):
        self._trimmed_mask=None;self.macro_biases=None
        for a in self._attentions:a._bias=None;a.attention.clear()
    def forward(self,vectors,uu=None):
        packed=self.reference(vectors,uu=uu);b,_,n,_=packed.shape
        if self._trimmed_mask is None or self._trimmed_mask.shape!=(b,1,n):raise ValueError('Native trimmed pair mask mismatch')
        valid=self._trimmed_mask[:,0].bool();pair=valid[:,None,:,None]&valid[:,None,None,:]
        stem=torch.where(pair,packed[:,40:],0)
        for i,a in enumerate(self._attentions):
            a._bias=packed[:,8*i:8*(i+1)].contiguous().reshape(b*8,n,n);a.attention.bind(stem,valid)
        self.macro_biases=tuple(packed[:,8*i:8*(i+1)] for i in range(2,5))
        return packed[:,:8].contiguous()
