"""Independent dense component-sum reference; imports no production math."""
import math
import torch
from torch.nn import functional as F

def minkowski(a,b):
    terms=[a[...,i]*b[...,i] for i in range(4)]
    return terms[0]-terms[1]-terms[2]-terms[3]

def observer_square(v,u):
    return 2*minkowski(v,u)**2-minkowski(v,v)

def scalar_normalize(s,gain=None):
    result=s/torch.sqrt(sum(s[...,i]**2 for i in range(s.shape[-1]))/s.shape[-1]+1e-5)[...,None]
    return result if gain is None else result*gain

def vector_normalize(v,u,gain=None):
    squares=observer_square(v,u)
    denominator=torch.sqrt(sum(squares[...,i] for i in range(v.shape[-2]))/(4*v.shape[-2])+1e-5)
    result=v/denominator[...,None,None]
    return result if gain is None else result*gain[...,None]

def linear(x,params,name):return F.linear(x,params[name+'.weight'],params.get(name+'.bias'))

def vector_linear(v,params,name):
    return torch.stack([F.linear(v[...,component],params[name+'.weight']) for component in range(4)],-1)

def normalization(s,v,u,params,name):
    return scalar_normalize(s,params[name+'.scalar_gain']),vector_normalize(v,u,params[name+'.vector_gain'])

def block(s,v,m,u,params,prefix,heads,depth,*,masks=None,return_intermediates=False):
    batch,length,width=s.shape;cv=v.shape[-2];ds=width//heads;dv=cv//heads
    ns,nv=normalization(s,v,u,params,prefix+'.norm1')
    qkv_s=linear(ns,params,prefix+'.attention.qkv_s').reshape(batch,length,3,heads,ds).permute(2,0,3,1,4)
    qkv_v=vector_linear(nv,params,prefix+'.attention.qkv_v').reshape(batch,length,3,heads,dv,4).permute(2,0,3,1,4,5)
    qs,ks,vs=[scalar_normalize(x) for x in qkv_s]
    qv,kv,vv=[vector_normalize(x,u) for x in qkv_v]
    score=torch.einsum('bhid,bhjd->bhij',qs,ks)
    for mu,sign in enumerate((1,-1,-1,-1)):
        score=score+sign*torch.einsum('bhic,bhjc->bhij',qv[...,mu],kv[...,mu])
    score=score/math.sqrt(ds+4*dv)
    attention=torch.softmax(score.masked_fill(~m[:,None,None,:],-torch.inf),-1)
    if masks is not None:attention=attention*masks['attention']
    os=torch.einsum('bhij,bhjd->bhid',attention,vs).transpose(1,2).reshape(batch,length,width)
    ov=torch.stack([torch.einsum('bhij,bhjc->bhic',attention,vv[...,mu]) for mu in range(4)],-1)
    ov=ov.transpose(1,2).reshape(batch,length,cv,4)
    os=linear(os,params,prefix+'.attention.out_s');ov=vector_linear(ov,params,prefix+'.attention.out_v')
    if masks is not None:os=os*masks['attn_scalar'];ov=ov*masks['attn_vector']
    alpha=1/math.sqrt(2*depth)
    s=torch.where(m[...,None],s+alpha*os,0);v=torch.where(m[...,None,None],v+alpha*ov,0)
    ns,nv=normalization(s,v,u,params,prefix+'.norm2')
    av=vector_linear(nv,params,prefix+'.a_v');bv=vector_linear(nv,params,prefix+'.b_v');cvv=vector_linear(nv,params,prefix+'.c_v')
    t=torch.asinh(.5*minkowski(av,bv))
    hs=F.gelu(linear(ns,params,prefix+'.u_s')+linear(t,params,prefix+'.p_t'),approximate='none')*linear(ns,params,prefix+'.g_s')
    hv=2*torch.sigmoid(linear(ns,params,prefix+'.d_s')+t)[...,None]*cvv
    os=linear(hs,params,prefix+'.out_s');ov=vector_linear(hv,params,prefix+'.out_v')
    if masks is not None:os=os*masks['ffn_scalar'];ov=ov*masks['ffn_vector']
    result=(torch.where(m[...,None],s+alpha*os,0),torch.where(m[...,None,None],v+alpha*ov,0))
    return (*result,dict(score=score,probability=attention,contraction=t,hidden_scalar=hs,hidden_vector=hv)) if return_intermediates else result

def forward(ordinary,p,m,params,*,heads,depth,observer=None,beam=None,masks=None,return_states=False):
    u=p.new_tensor([1,0,0,0]) if observer is None else observer
    z=p.new_tensor([0,0,0,1]) if beam is None else beam
    ordinary=torch.where(m[...,None],ordinary,0);p=torch.where(m[...,None],p,0)
    n=m.sum(-1);t=p/20
    a=torch.sqrt(1+observer_square(t,u).sum(-1)/n)
    q=t/a[:,None,None];mean=q.sum(1)/n[:,None]
    embedded=linear(F.gelu(linear(ordinary,params,'embed1'),approximate='none'),params,'embed2')
    embedded=torch.where(m[...,None],embedded,0)
    jet=params['jet_token']+linear(torch.stack((n.to(p.dtype)/128,a.log()),-1),params,'jet_stats')
    s=torch.cat((jet[:,None],embedded),1);qq=torch.cat((mean[:,None],q),1)
    source=torch.stack((qq,u.expand_as(qq),z.expand_as(qq)),2)
    v=vector_linear(source,params,'vector_input')
    valid=torch.cat((torch.ones_like(m[:,:1]),m),1);v=torch.where(valid[...,None,None],v,0)
    stages=[]
    for i in range(depth):
        s,v=block(s,v,valid,u,params,'blocks.'+str(i),heads,depth,masks=None if masks is None else masks[i])
        if return_states:stages.append((s,v))
    ns,nv=normalization(s[:,0],v[:,0],u,params,'final_norm')
    features=torch.stack((torch.asinh(minkowski(nv,u)),torch.asinh(minkowski(nv,z)),torch.asinh(.5*minkowski(nv,nv))),-1).flatten(-2)
    logits=linear(F.gelu(linear(torch.cat((ns,features),-1),params,'classifier1'),approximate='none'),params,'classifier2')
    return (logits,stages) if return_states else logits
