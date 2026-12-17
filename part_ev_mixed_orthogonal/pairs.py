"""Native pair packing/BN populations with heterogeneous head offsets."""
from copy import deepcopy
import torch
from torch import nn

class HybridPairs(nn.Module):
    widths=(8,8,8,8,6,6,6,6)
    def __init__(self,old,attentions):
        super().__init__();self.reference=old.reference
        for i in range(4,8):
            head=self.reference.embed.heads[i]
            conv,bn=head[0],head[1]
            conv.out_channels=6;conv.weight=nn.Parameter(conv.weight[:6].detach().clone());conv.bias=nn.Parameter(conv.bias[:6].detach().clone())
            bn.num_features=6;bn.weight=nn.Parameter(bn.weight[:6].detach().clone());bn.bias=nn.Parameter(bn.bias[:6].detach().clone())
            bn.running_mean=bn.running_mean[:6].clone();bn.running_var=bn.running_var[:6].clone()
        self.reference.out_dim=120
        object.__setattr__(self,'_attentions',tuple(attentions));self._trimmed_mask=None
    def capture_mask(self,module,inputs,output):self._trimmed_mask=output[2]
    def clear(self):
        self._trimmed_mask=None
        for a in self._attentions:a._bias=None;a.attention.clear()
    def forward(self,vectors,uu=None):
        packed=self.reference(vectors,uu=uu);b,_,n,_=packed.shape
        if self._trimmed_mask is None or self._trimmed_mask.shape!=(b,1,n):raise ValueError('Hybrid native trimmed mask mismatch')
        valid=self._trimmed_mask[:,0].bool();pair=valid[:,None,:,None]&valid[:,None,None,:]
        stem=torch.where(pair,packed[:,56:],0);start=0
        for width,a in zip(self.widths,self._attentions):
            a._bias=packed[:,start:start+width].contiguous().reshape(b*width,n,n);start+=width
            a.attention.bind(stem,valid)
        return packed[:,:8].contiguous()
