"""Full signed covariance geometry, preserved marginal statistics and gated readout."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import SCIENCE as C
from . import moments as M,matrix_root as NS
from .observations import typed,record,record_health


def features(x,raw_score,valid,*,checkpointed=True,diagonal=False,identity=None):
    with torch.profiler.record_function('covariance.masses'):
        moment=M.compute(x,raw_score,valid)
    result=NS.shrink_root(moment['covariance'],moment['neff'],checkpointed=checkpointed,
                          diagonal=diagonal,identity=identity)
    n=moment['n'];neff=moment['neff'];trace=moment['trace']
    gvar=trace/(trace+32*C['absolute_floor']);gsupp=(neff-1)/(neff+3)
    statistics=torch.cat((moment['mu'],moment['variance_scale'],torch.stack((
        torch.log1p(n)/math.log(129),torch.log1p(neff)/math.log(129),neff/n,result['alpha'],
        torch.log1p(trace)/math.log(33),gvar),-1)),-1)
    M.finite(statistics,'statistics packet');typed('statistics',statistics)
    return dict(result,moment=moment,statistics=statistics,gate=gvar*gsupp,gvar=gvar,gsupp=gsupp)


class CovarianceHead(nn.Module):
    def __init__(self,*,checkpointed=True):
        super().__init__();self.checkpointed=checkpointed
        self.norm=nn.LayerNorm(128)
        self.view_hidden=nn.Linear(128,64);self.view_out=nn.Linear(64,32)
        self.scorer=nn.Linear(32,1)
        self.geometry_hidden=nn.Linear(528,128);self.geometry_out=nn.Linear(128,64)
        self.statistics_hidden=nn.Linear(70,64);self.statistics_out=nn.Linear(64,32)
        self.fusion_hidden=nn.Linear(224,128);self.output=nn.Linear(128,10)
        indices=torch.triu_indices(32,32)
        self.register_buffer('upper_indices',indices)
        self.register_buffer('svec_scale',torch.where(indices[0]==indices[1],
            torch.ones(528,dtype=torch.float64),torch.full((528,),math.sqrt(2),dtype=torch.float64)))
        self.register_buffer('identity',torch.eye(32,dtype=torch.float64))
        for module in self.modules():
            if isinstance(module,nn.Linear):nn.init.xavier_uniform_(module.weight);nn.init.zeros_(module.bias)
        nn.init.zeros_(self.scorer.weight);nn.init.zeros_(self.scorer.bias)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def linear(self,module,x):return M.finite(module(x),'neural preactivation')

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
        for name in ('identity','upper_indices','svec_scale'):
            expected=getattr(self,name);actual=state_dict.get(prefix+name)
            if actual is not None and (actual.dtype!=expected.dtype or actual.shape!=expected.shape
                    or not torch.equal(actual.cpu(),expected.cpu())):
                error_msgs.append('Fixed covariance numerical constant changed: '+prefix+name)
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs)

    def project(self,h,valid):
        with torch.profiler.record_function('covariance.view'):
            safe=torch.where(valid[...,None],h.float(),torch.zeros_like(h,dtype=torch.float32))
            z=M.finite(self.norm(safe),'normalized view')
            x=self.linear(self.view_out,F.silu(self.linear(self.view_hidden,z))).tanh()
            return torch.where(valid[...,None],x,torch.zeros_like(x))

    def from_projected(self,x,raw_score,context,valid,*,core=None,diagonal=False):
        with torch.autocast(context.device.type,enabled=False):
            return self._from_projected(x,raw_score,context,valid,core=core,diagonal=diagonal)

    def _from_projected(self,x,raw_score,context,valid,*,core=None,diagonal=False):
        data=(features(x,raw_score,valid,checkpointed=self.checkpointed,diagonal=diagonal,identity=self.identity)
              if core is None else core(x,raw_score,valid,diagonal=diagonal))
        with torch.profiler.record_function('covariance.svec_encode'):
            i,j=self.upper_indices
            packet=data['root'][:,i,j]*self.svec_scale
            data['svec']=packet;typed('svec',packet)
            hg=self.linear(self.geometry_out,F.silu(self.linear(self.geometry_hidden,packet.float())))
            hs=self.linear(self.statistics_out,F.silu(self.linear(self.statistics_hidden,data['statistics'].float())))
            typed('neural',hg)
        with torch.profiler.record_function('covariance.fusion'):
            joint=torch.cat((context.float(),hg,hs),-1)
            raw=self.linear(self.output,F.silu(self.linear(self.fusion_hidden,joint)))
            correction=data['gate'][:,None].float()*raw
            M.finite(correction,'residual correction');typed('correction',correction)
        record_health(data,correction)
        record(dict(trace=data['moment']['trace'],neff=data['moment']['neff'],alpha=data['alpha'],
            root_residual=data['root_residual'],coupled_residual=data['coupled_residual'],
            gate=data['gate'],correction=correction))
        return correction,data

    def forward_details(self,h,context,valid,*,core=None,diagonal=False):
        with torch.autocast(h.device.type,enabled=False):
            x=self.project(h,valid);typed('projection',x)
            with torch.profiler.record_function('covariance.scorer'):
                raw=self.linear(self.scorer,x).squeeze(-1);typed('score_linear',raw)
            return self.from_projected(x,raw,context,valid,core=core,diagonal=diagonal)

    def forward(self,h,context,valid):return self.forward_details(h,context,valid)[0]
