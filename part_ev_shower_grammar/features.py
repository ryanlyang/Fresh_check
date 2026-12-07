"""Compact contextual potentials and normalized local-marginal readout."""
import torch
from torch import nn
from torch.nn import functional as F
from .inference import infer,health
from .packing import grouped_sum
from .observations import observe,summaries


def norm(x):return F.layer_norm(x,(x.shape[-1],),eps=1e-5)
def center1(x):return x-x.mean(-1,keepdim=True)
def center2(x):return x-x.mean(-1,keepdim=True)-x.mean(-2,keepdim=True)+x.mean((-1,-2),keepdim=True)


class GrammarHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.leaf=nn.Linear(128,64);self.node1=nn.Linear(144,128);self.node2=nn.Linear(128,64)
        self.unary=nn.Linear(64,8);self.compatibility=nn.Linear(64,64)
        self.edge1=nn.Linear(136,64);self.edge2=nn.Linear(64,64);self.physical=nn.Linear(16,32)
        self.fusion=nn.Linear(778,128);self.output=nn.Linear(128,10,bias=False)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:nn.init.zeros_(module.bias)
        nn.init.zeros_(self.output.weight)

    def forward(self,H,z,tree):
        p=tree;device=H.device
        with torch.autocast(device.type,enabled=False):
            diagonal=p['membership'][:,torch.arange(p['N'],device=device),torch.arange(p['N'],device=device)].bool()
            h=norm(H.float().masked_fill(~diagonal[:,:,None],0));observe('feature_norm',h)
            h=h.masked_fill(~diagonal[:,:,None],0)
        with torch.profiler.record_function('grammar.contextual_features'):
            L=F.gelu(self.leaf(h)).float().masked_fill(~diagonal[:,:,None],0)
            with torch.profiler.record_function('grammar.membership_pools'),torch.autocast(device.type,enabled=False):
                bank=p['membership'];count=bank.sum(2,keepdim=True).clamp_min(1)
                avg=torch.bmm(bank,L)/count
                energy=bank*p['energy'][:,None,:];den=energy.sum(2,keepdim=True)
                weighted=torch.bmm(energy,L)/den.clamp_min(1e-12)
                weighted=torch.where(den>1e-12,weighted,avg);observe('membership_pool',weighted)
                compact=torch.cat((avg[p['node_jet'],p['node_slot']],weighted[p['node_jet'],p['node_slot']],p['physical']),1)
            node=self.node2(F.gelu(self.node1(compact)))
            with torch.autocast(device.type,enabled=False):node=norm(node.float());observe('node_norm',node)
            with torch.profiler.record_function('grammar.potential_mlp'):
                raw_u=self.unary(node);raw_g=self.compatibility(node[p['internal']])
            edges=p['edges'];edgein=torch.cat((node[p['internal'][edges[:,0]]],node[edges[:,1]],p['edge_physical']),1)
            with torch.profiler.record_function('grammar.potential_mlp'):raw_e=self.edge2(F.gelu(self.edge1(edgein)))
            with torch.autocast(device.type,enabled=False):
                U=center1(raw_u.float().tanh());G=center2(raw_g.float().reshape(-1,8,8).tanh())
                E=center2(raw_e.float().reshape(-1,8,8).tanh())/p['arity'][edges[:,0]].float().sqrt()[:,None,None]
                observe('potentials',U,G,E)
        with torch.autocast(device.type,enabled=False):
            posterior=getattr(self,'inference',infer)(U,G,E,p);healthy,error=health(posterior,p)
            healthy=healthy&torch.stack([torch.isfinite(x).all() for x in (raw_u,raw_g,raw_e,node,L)]).all()
            q=posterior.logq.exp();nu=posterior.lognu.exp();eta=posterior.logeta.exp();xi=posterior.logxi.exp()
            mi_eta=(eta*(posterior.logeta-posterior.logq[p['internal']][:,:,None]-posterior.lognu[:,None,:])).sum((1,2))
            mi_xi=(xi*(posterior.logxi-posterior.lognu[edges[:,0]][:,:,None]-posterior.logq[edges[:,1]][:,None,:])).sum((1,2))
            healthy=healthy&torch.isfinite(torch.cat((mi_eta,mi_xi))).all()
            healthy=healthy&((torch.cat((mi_eta,mi_xi))>=-2e-5)&(torch.cat((mi_eta,mi_xi))<=2.0794415416798357+2e-5)).all()
            observe('mutual_information',mi_eta,mi_xi)
        phys=self.physical(p['physical'][p['internal']])
        with torch.profiler.record_function('grammar.readout'),torch.autocast(device.type,enabled=False):
            f=norm(F.gelu(phys.float()));nw=p['node_weights'];ew=p['edge_weights']
            pooled_eta=grouped_sum(eta.flatten(1)*nw[:,None],p['mode_reduce'])
            pooled_xi=grouped_sum(xi.flatten(1)*ew[:,None],p['edge_reduce'])
            state=grouped_sum((q[p['internal']][:,:,None]*f[:,None,:]).flatten(1)*nw[:,None],p['mode_reduce'])
            mode=grouped_sum((nu[:,:,None]*f[:,None,:]).flatten(1)*nw[:,None],p['mode_reduce'])
            mies=grouped_sum((mi_eta*nw)[:,None],p['mode_reduce'])/2.0794415416798357
            mixs=grouped_sum((mi_xi*ew)[:,None],p['edge_reduce'])/2.0794415416798357
            summary=torch.cat((z.float(),q[p['roots']],pooled_eta,pooled_xi,state,mode,mies,mixs),1)
            observe('summary',summary)
        fused=F.gelu(self.fusion(summary))
        with torch.autocast(device.type,enabled=False):
            delta=center1(self.output(fused.float()))*(~p['singleton'])[:,None]
            observe('output',delta)
            healthy=healthy&torch.isfinite(delta).all()
            self.last_health=torch.stack((healthy,error<=3e-5)).detach()
            summaries(posterior,U,G,E,(raw_u,raw_g,raw_e),mi_eta,mi_xi,delta,p)
            return torch.where(healthy,delta,torch.full_like(delta,float('nan')))
