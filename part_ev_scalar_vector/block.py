"""Two active coupled residual sublayers; no physical-vector repair."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .attention import Attention,VectorLinear,dropout
from .norm import Norm
from .geometry import dot,dtype
from .observations import typed,finite,observe,RECORD,saturation

def update_observation(name,s,v,ds,dv,valid):
    if RECORD.get() is None:return
    with torch.no_grad():
        sr=ds.norm(dim=-1)/(s.norm(dim=-1)+1e-6)
        vr=dv.flatten(-2).norm(dim=-1)/(v.flatten(-2).norm(dim=-1)+1e-6)
        observe('updates',**{name+'_scalar':sr[valid],name+'_vector':vr[valid]})

class Block(nn.Module):
    def __init__(self,width=128,vector_width=32,heads=8,depth=12,query_chunk=32,p=.1):
        super().__init__();self.alpha=1/math.sqrt(2*depth);self.p=p
        self.norm1=Norm(width,vector_width);self.norm2=Norm(width,vector_width)
        self.attention=Attention(width,vector_width,heads,query_chunk,p)
        self.u_s=nn.Linear(width,2*width);self.g_s=nn.Linear(width,2*width)
        self.a_v=VectorLinear(vector_width,2*vector_width);self.b_v=VectorLinear(vector_width,2*vector_width)
        self.c_v=VectorLinear(vector_width,2*vector_width)
        self.p_t=nn.Linear(2*vector_width,2*width,bias=False);self.d_s=nn.Linear(width,2*vector_width)
        self.out_s=nn.Linear(2*width,width);self.out_v=VectorLinear(2*vector_width,vector_width)

    @torch.profiler.record_function('scalar_vector.block')
    def forward(self,s,v,valid,observer,lab=True,masks=None):
        ns,nv=self.norm1(s,v,observer,lab);ds,dv=self.attention(ns,nv,valid,observer,lab,masks)
        update_observation('attention',s,v,ds,dv,valid)
        s=torch.where(valid[...,None],s+self.alpha*ds,0);v=torch.where(valid[...,None,None],v+self.alpha*dv,0)
        with torch.profiler.record_function('scalar_vector.ffn'):
            ns,nv=self.norm2(s,v,observer,lab)
            av,bv,cv=self.a_v(nv),self.b_v(nv),self.c_v(nv)
            with torch.autocast(s.device.type,enabled=False):
                raw=finite(.5*dot(av,bv),'FFN contraction');t=typed('contraction',torch.asinh(raw))
            us,pt,gs,gate=self.u_s(ns),self.p_t(t),self.g_s(ns),self.d_s(ns)
            for name,value in (('scalar expansion',us),('cross contraction expansion',pt),('GLU expansion',gs),('vector gate preactivation',gate)):
                finite(value,name)
            with torch.autocast(s.device.type,enabled=False):
                hs=F.gelu(us.to(dtype(s))+pt.to(dtype(s)),approximate='none')*gs.to(dtype(s))
                multiplier=2*torch.sigmoid(gate.to(dtype(s))+t)
                hv=typed('gate',multiplier[...,None]*cv)
                finite(hs,'scalar GLU');finite(hv,'vector gate')
                observe('ffn',gate=multiplier,contraction=t)
                saturation(multiplier)
            ds=self.out_s(hs).to(dtype(s));dv=self.out_v(hv)
            ds=dropout(ds,self.p,self.training,mask=None if masks is None else masks['ffn_scalar'])
            dv=dropout(dv,self.p,self.training,vector=True,mask=None if masks is None else masks['ffn_vector'])
            update_observation('ffn',s,v,ds,dv,valid)
            s=torch.where(valid[...,None],s+self.alpha*ds,0);v=torch.where(valid[...,None,None],v+self.alpha*dv,0)
            typed('residual',s);finite(s,'scalar residual');finite(v,'vector residual')
            return s,v
