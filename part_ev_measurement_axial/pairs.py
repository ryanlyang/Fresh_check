"""Native learned pair maps on valid-only deterministic triangular packing."""
from copy import deepcopy
import torch
from torch import nn

class PairEncoder(nn.Module):
    def __init__(self,native):
        super().__init__()
        from part_ev_fullscale.model import _BiasAndStem
        split=_BiasAndStem(native.embed)
        self.prefix=split.prefix
        self.heads=nn.ModuleList([split.projection]+[deepcopy(split.projection) for _ in range(7)])
        self.last_packing=None

    @staticmethod
    def geometry(vectors,valid):
        from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
        b,_,n=vectors.shape
        i,j=torch.tril_indices(n,n,device=vectors.device)
        keep=valid[:,i]&valid[:,j]
        batch,ordinal=keep.nonzero(as_tuple=True)
        ii,jj=i[ordinal],j[ordinal]
        with torch.no_grad(),torch.autocast(vectors.device.type,enabled=False):
            raw=pairwise_lv_fts(vectors.float()[batch,:,ii],vectors.float()[batch,:,jj],num_outputs=4)
        if not bool(raw.isfinite().all()):raise FloatingPointError('Native FP32 geometry domain')
        return raw,(batch,ii,jj),n

    def forward(self,vectors,valid,*,fixed_geometry=None):
        raw,index,n=self.geometry(vectors,valid) if fixed_geometry is None else fixed_geometry
        b=len(valid);count=raw.shape[0]
        if self.training and count<2:raise ValueError('Native training BN needs at least two valid pairs')
        learned=raw.to(next(self.parameters()).dtype).T.unsqueeze(0)
        stem=self.prefix(learned)
        heads=[h(stem) for h in self.heads]
        batch,i,j=index
        def scatter(value):
            value=value.squeeze(0).T
            result=value.new_zeros((b,n,n,value.shape[-1]))
            result[batch,i,j]=value
            off=i!=j
            result[batch[off],j[off],i[off]]=value[off]
            return result
        z=scatter(stem)
        bias=torch.stack([scatter(h).permute(0,3,1,2) for h in heads])
        self.last_packing=dict(pairs=count,expected=int((valid.sum(-1)*(valid.sum(-1)+1)//2).sum()),
                               order='batch_lower_triangle',batchnorm_modules=12)
        return z,bias
