"""Fused native State-EV plus distinct-sender readout in pure query tiles."""
import torch
from torch import nn
from torch.nn import functional as F
from part_ev_state_speed.model import FastStateMessage
from part_ev_message_study.model import normalize,chunk_call
from .moments import distinct_moments,normalize_positive,order_views,sensitive_dtype
from .observations import typed,record

STAT_NAMES=tuple(f'order{q}.{field}' for q in (2,3,4) for field in
    ('descriptor_rms','correction_rms','mass','rho','unsupported'))+('senders','native_state_rms','manybody_sum_rms')

class ManyBodyHead(nn.Module):
    def __init__(self,block='block7'):
        super().__init__();self.block=block
        self.readout2=nn.Parameter(torch.zeros(8,16,192))
        self.readout3=nn.Parameter(torch.zeros(8,16,192))
        self.readout4=nn.Parameter(torch.zeros(8,16,64))
        self.factor=nn.Linear(32,96);self.score=nn.Linear(32,8)
        nn.init.xavier_uniform_(self.factor.weight);nn.init.zeros_(self.factor.bias)
        nn.init.zeros_(self.score.weight);nn.init.zeros_(self.score.bias)

    def details(self,r,eligible,*,retain_views=False):
        if r.ndim!=4 or r.shape[-1]!=32 or eligible.shape!=r.shape[:-1] or eligible.dtype!=torch.bool:
            raise ValueError('Head requires [B,C,N,32] features and bool eligibility')
        clean=torch.where(eligible[...,None],r,0)
        with torch.profiler.record_function('manybody.role_projection'):
            projected=self.factor(clean);scores=self.score(clean)
        with torch.autocast(r.device.type,enabled=False),torch.profiler.record_function('manybody.weight_normalization'):
            dtype=sensitive_dtype(r)
            roles=typed('roles',projected.to(dtype).tanh(),self.block)
            roles=torch.where(eligible[...,None],roles,0)
            raw=1+.5*scores.to(dtype).tanh()
            pi=normalize_positive(raw.permute(0,3,1,2),eligible)
            fit=distinct_moments(*roles.chunk(3,-1),pi,eligible,block=self.block)
            source_ok=(torch.isfinite(clean).all((-1,-2))&torch.isfinite(projected).all((-1,-2))
                       &torch.isfinite(scores).all((-1,-2)))[:,None].expand(fit['flags'].shape[:-1])
            output=None;statistics={};views=[]
            for index,(value,rho,readout,families) in enumerate(zip(fit['means'],fit['rho'],
                    (self.readout2,self.readout3,self.readout4),(3,3,1)),2):
                raw_view,normalized=order_views(value,rho,family_count=families,block=self.block)
                if retain_views:views.append((raw_view,normalized))
                with torch.profiler.record_function('manybody.readouts'):
                    width=value.shape[-1]
                    left=typed('readout',torch.einsum('hod,bhid->bhio',readout[...,:width],raw_view),self.block)
                    right=typed('readout',torch.einsum('hod,bhid->bhio',readout[...,width:],normalized),self.block)
                    output=left if output is None else output+left
                    output=output+right
                with torch.no_grad():
                    statistics[f'order{index}.descriptor_rms']=value.square().mean(-1).sqrt()
                    statistics[f'order{index}.correction_rms']=(left+right).square().mean(-1).sqrt()
                    statistics[f'order{index}.mass']=fit['masses'][index-2].detach()
                    statistics[f'order{index}.rho']=rho.detach()
                    statistics[f'order{index}.unsupported']=(~fit['available'][index-2]).to(dtype)
            typed('head_sum',output,self.block)
            flags=torch.cat((fit['flags'],source_ok[...,None],torch.isfinite(output).all(-1)[...,None]),-1)
            statistics['senders']=fit['count'].to(dtype)
        return dict(fit=fit,views=views,message=output,flags=flags,statistics=statistics,
                    factors=roles,scores=scores)

    def forward(self,r,eligible,*,summarize=False):
        result=self.details(r,eligible)
        if summarize:
            stats=torch.stack([result['statistics'][name] for name in STAT_NAMES[:-2]],-1)
            return result['message'],result['flags'],stats
        return result['message'],result['flags']


class ManyBodyStateMessage(FastStateMessage):
    """Upgrade only last-two state objects; retain original parameter/cache identity."""
    def fused_tile(self,weights,pairs,receiver,sender,pair_valid,eligible):
        with torch.profiler.record_function('manybody.native_state_features'):
            g=self.edge(pairs);p,q=receiver[:,:,None],sender[:,None]
            features=F.gelu(normalize(g+p+q+p*q)).masked_fill(~pair_valid[...,None],0)
            pooled=torch.einsum('bhij,bijr->bhir',weights,features)
            native=torch.einsum('hor,bhir->bhio',self.output,pooled)
        new,flags,stats=self.many_body(features,eligible,summarize=True)
        combined=native+new.to(native.dtype)
        with torch.no_grad():
            stats=torch.cat((stats,native.detach().float().square().mean(-1,keepdim=True).sqrt(),
                new.detach().float().square().mean(-1,keepdim=True).sqrt()),-1)
        return torch.where(flags.all(),combined,torch.full_like(combined,float('nan'))),flags,stats

    def forward(self,weights,stem,query,valid):
        normalized_pairs=self.cache.get(stem)
        states=normalize(query.transpose(0,1));p,q=self.receiver(states),self.sender(states)
        outputs=[];senders=torch.arange(weights.shape[-1],device=weights.device)
        for start in range(0,weights.shape[2],self.chunk_size):
            stop=min(start+self.chunk_size,weights.shape[2])
            pair=valid[:,start:stop,None]&valid[:,None,:]
            receivers=torch.arange(start,stop,device=weights.device)
            eligible=pair&(receivers[:,None]!=senders[None,:])[None]
            args=(weights[:,:,start:stop],normalized_pairs[:,start:stop],p[:,start:stop],q,pair,eligible)
            combined,flags,stats=chunk_call(self,self.fused_tile,*args) if self.checkpointed else self.fused_tile(*args)
            # The tile is pure. Observations happen outside checkpointing, so
            # backward recomputation cannot duplicate logs or consult observers.
            record(self.many_body.block,flags,{name:stats[...,i] for i,name in enumerate(STAT_NAMES)})
            outputs.append(combined)
        return torch.cat(outputs,2)
