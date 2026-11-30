"""Independent tiny event/particle/head/depth reference, never production helpers."""
import torch
from torch.nn import functional as F
from .model import RoutingTransformer
from .routing import SourceEntry

def encode(module,delta,valid):
    dtype=torch.float64 if delta.dtype==torch.float64 else torch.float32
    with torch.autocast(delta.device.type,enabled=False):
        safe=delta.masked_fill(~valid[...,None],0).to(dtype)
        norm=F.layer_norm(safe,(128,),None,None,1e-5)
    return SourceEntry(F.linear(norm,module.key.weight).reshape(*safe.shape[:2],4,16),
        F.linear(safe,module.value.weight).reshape(*safe.shape[:2],4,32))

def consume(module,current,valid,identities,entries):
    """Explicit head/depth contractions, with native dtype restoration."""
    dtype=torch.float64 if current.dtype==torch.float64 else torch.float32
    safe=current.masked_fill(~valid[...,None],0)
    with torch.autocast(current.device.type,enabled=False):
        norm=F.layer_norm(safe.to(dtype),(128,),module.norm.weight,module.norm.bias,1e-5)
    query=F.linear(norm,module.query.weight).reshape(*safe.shape[:2],4,16)
    with torch.autocast(current.device.type,enabled=False):
        jets=[]
        for b in range(current.shape[0]):
            particles=[]
            for i in range(current.shape[1]):
                heads=[]
                for a in range(4):
                    scores=[torch.zeros((),device=current.device,dtype=dtype)]
                    for g,entry in enumerate(entries):
                        key=entry.key[b,i,a].to(dtype) if valid[b,i] else torch.zeros(16,device=current.device,dtype=dtype)
                        scores.append(sum(query[b,i,a,d].to(dtype)*(key[d]+identities[g,a,d])
                            for d in range(16))/4+module.priors[a,g])
                    p=torch.stack(scores).softmax(0)
                    channels=[]
                    for d in range(32):
                        if valid[b,i]:
                            value=sum(p[g+1]*entry.value[b,i,a,d].to(dtype) for g,entry in enumerate(entries))
                        else:value=torch.zeros((),device=current.device,dtype=dtype)
                        channels.append(value)
                    heads.append(torch.stack(channels))
                particles.append(torch.cat(heads))
            jets.append(torch.stack(particles))
        mixture=torch.stack(jets)
        correction=F.linear(mixture,module.output.weight).masked_fill(~valid[...,None],0)
        return (current.to(dtype)+correction).to(current.dtype)

class OracleTransformer(RoutingTransformer):
    """Only disposable nonzero integration probes use the slow oracle."""
    def encode_source(self,delta,group,valid):
        entry=encode(self.depth_routing.source,delta,valid)
        return entry,torch.isfinite(entry.key).all()&torch.isfinite(entry.value).all()
    def route_input(self,site,hidden,valid,bank):
        result=consume(self.depth_routing.consumers[site-3],hidden.transpose(0,1),
            valid,self.depth_routing.identities,bank)
        return result.transpose(0,1),torch.isfinite(result).all()
