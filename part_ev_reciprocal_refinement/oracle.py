"""Independent native-boundary equations and scalar-autograd finite refinement."""
import math
import torch
from torch.nn import functional as F
from .energy import scalar_force,potential,finite_program

def ln(x,s,p):return F.layer_norm(x,(x.shape[-1],),s.get(p+'.weight'),s.get(p+'.bias'),1e-5)
def linear(x,s,p):return F.linear(x,s[p+'.weight'],s.get(p+'.bias'))
def normalize(x):return F.layer_norm(x,(x.shape[-1],),None,None,1e-5)

def geometry(vectors):
    """Independent FP32 expression including padded pairs and diagonal entries."""
    v=vectors.float();n=v.shape[-1];i,j=torch.tril_indices(n,n,device=v.device)
    a,b=v[:,:,i],v[:,:,j]
    def coordinates(x):
        pt=(x[:,0].square()+x[:,1].square()).sqrt()
        y=.5*torch.log(1+2*x[:,2]/(x[:,3]-x[:,2]).clamp_min(1e-20))
        return pt,y,torch.atan2(x[:,1],x[:,0])
    pa,ya,fa=coordinates(a);pb,yb,fb=coordinates(b)
    phi=(fa-fb+math.pi)%(2*math.pi)-math.pi;delta=((ya-yb).square()+phi.square()).sqrt()
    pmin=torch.minimum(pa,pb);total=a+b
    mass=total[:,3].square()-total[:,:3].square().sum(1)
    return torch.stack(((pmin*delta).clamp_min(1e-8).log(),(pmin/(pa+pb).clamp_min(1e-8)).clamp_min(1e-8).log(),delta.clamp_min(1e-8).log(),mass.clamp_min(1e-8).log()),1)
def bn(x,s,p,training=False):
    axes=(0,2)
    mean=x.mean(axes) if training else s[p+'.running_mean']
    var=x.var(axes,unbiased=False) if training else s[p+'.running_var']
    return (x-mean[None,:,None])/(var[None,:,None]+1e-5).sqrt()*s[p+'.weight'][None,:,None]+s[p+'.bias'][None,:,None]

def pair(raw,s,n):
    p='mod.pair_embed.reference.embed';stem=raw
    for i in range(10):
        name=p+f'.prefix.{i}'
        if name+'.running_mean' in s:stem=bn(stem,s,name)
        elif name+'.weight' in s:stem=F.conv1d(stem,s[name+'.weight'],s[name+'.bias'])
        else:stem=F.gelu(stem)
    i,j=torch.tril_indices(n,n);b=len(raw)
    def scatter(value):
        # Index-copy to a flattened dense matrix is a different scatter program
        # from native double advanced-index assignment; diagonal is written once.
        index=i*n+j;off=i!=j
        index=torch.cat((index,j[off]*n+i[off]));source=torch.cat((value,value[:,:,off]),-1)
        return value.new_zeros((b,value.shape[1],n*n)).index_copy(-1,index,source).reshape(b,value.shape[1],n,n)
    biases=[]
    for k in range(5):
        name=p+f'.heads.{k}';out=F.conv1d(stem,s[name+'.0.weight'],s[name+'.0.bias'])
        biases.append(scatter(F.gelu(bn(out,s,name+'.1'))))
    return scatter(stem),biases

def attention(x,s,p,valid,bias,z):
    ap=p+'.attn.attention';rp=ap+'.reference';n,b,_=x.shape
    h=8;info=None;input_x=x
    q,k,v=F.linear(input_x,s[rp+'.in_proj_weight'],s[rp+'.in_proj_bias']).split((128,128,128),-1)
    q,k=[t.reshape(n,b,h,16).permute(1,2,0,3) for t in (q,k)];v=v.reshape(n,b,8,16).permute(1,2,0,3)
    a=(torch.einsum('bhid,bhjd->bhij',q*.25,k)+bias).masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
    ordinary=torch.einsum('bhij,bhjd->bhid',a,v[:,:h])
    ordinary=F.linear(ordinary.permute(2,0,1,3).reshape(n,b,128),s[rp+'.out_proj.weight'],s[rp+'.out_proj.bias'])
    ev=torch.einsum('hod,bhid->bhio',s[ap+'.edge_projection'],torch.einsum('bhij,bdij->bhid',a,z))
    states=normalize(x.transpose(0,1));sp=ap+'.state'
    r=linear(states,s,sp+'.receiver');send=linear(states,s,sp+'.sender')
    g=linear(normalize(z.permute(0,2,3,1)),s,sp+'.edge')
    code=F.gelu(normalize(g+r[:,:,None]+send[:,None]+r[:,:,None]*send[:,None]))
    code=torch.where((valid[:,:,None]&valid[:,None,:])[...,None],code,0)
    state=torch.einsum('hor,bhir->bhio',s[sp+'.output'],torch.einsum('bhij,bijr->bhir',a,code))
    messages=ev+state
    extra=F.linear(messages.permute(2,0,1,3).reshape(n,b,128),s[rp+'.out_proj.weight'],None)
    return ordinary+torch.where(valid.T[...,None],extra,0),info

def class_block(x,cls,s,p,valid):
    n,b,_=x.shape;u=ln(torch.cat((cls,x)),s,p+'.pre_attn_norm')
    w=s[p+'.attn.in_proj_weight'];bi=s[p+'.attn.in_proj_bias']
    q=F.linear(cls,w[:128],bi[:128]);k=F.linear(u,w[128:256],bi[128:256]);v=F.linear(u,w[256:],bi[256:])
    q=q.reshape(1,b,8,16).permute(1,2,0,3);k=k.reshape(n+1,b,8,16).permute(1,2,0,3);v=v.reshape(n+1,b,8,16).permute(1,2,0,3)
    mask=torch.cat((valid.new_ones((b,1)),valid),-1)
    a=torch.einsum('bhid,bhjd->bhij',q*.25,k).masked_fill(~mask[:,None,None,:],-torch.inf).softmax(-1)
    h=linear(torch.einsum('bhij,bhjd->bhid',a,v).permute(2,0,1,3).reshape(1,b,128),s,p+'.attn.out_proj')
    h=(h.reshape(1,b,8,16)*s[p+'.c_attn'][None,None,:,None]).transpose(-1,-2).reshape(1,b,128)
    h=ln(h,s,p+'.post_attn_norm')+cls
    f=F.gelu(linear(ln(h,s,p+'.pre_fc_norm'),s,p+'.fc1'))
    return linear(ln(f,s,p+'.post_fc_norm'),s,p+'.fc2')+s[p+'.w_resid']*h

def full(features,valid,s,raw_geometry,*,return_codes=False,scalar=True):
    n=features.shape[-1];h=bn(features,s,'mod.embed.input_bn').permute(2,0,1)
    for k in range(0,9,3):h=F.gelu(linear(ln(h,s,f'mod.embed.embed.{k}'),s,f'mod.embed.embed.{k+1}'))
    h=h.masked_fill(~valid.T[...,None],0);anchor=h.transpose(0,1).clone();z,bias=pair(raw_geometry,s,n)
    z=z.masked_fill(~(valid[:,None,:,None]&valid[:,None,None,:]),0)
    for k in range(2):
        p=f'mod.blocks.{k}';out,_=attention(ln(h,s,p+'.pre_attn_norm'),s,p,valid,bias[k],z)
        out=(out.reshape(n,len(valid),8,16)*s[p+'.c_attn'][None,None,:,None]).transpose(-1,-2).reshape(n,len(valid),128)
        h=ln(out,s,p+'.post_attn_norm')+h
        f=F.gelu(linear(ln(h,s,p+'.pre_fc_norm'),s,p+'.fc1'))
        h=linear(ln(f,s,p+'.post_fc_norm'),s,p+'.fc2')+s[p+'.w_resid']*h
    state=h.transpose(0,1).masked_fill(~valid[...,None],0);records={}
    for k in range(3):
        prefix=f'mod.macros.{k}.';P,T,t,q=(s[prefix+key] for key in ('P','T','t_raw','q_raw'))
        before=state;steps=[]
        for r in range(2):
            g=scalar_force(state,anchor,bias[k+2],valid,P,T,t,q,create_graph=True)
            output=torch.where(valid[...,None],state-(.5*t.sigmoid())*g,0)
            steps.append(dict(input=state,output=output,force=g));state=output
        records[k]=dict(input=before,anchor=anchor,bias=bias[k+2],valid=valid,steps=steps,
            parameters=dict(P=P,T=T,t_raw=t,q_raw=q))
    h=state.transpose(0,1);cls=s['mod.cls_token'].expand(1,len(valid),128)
    for k in range(2):cls=class_block(h,cls,s,f'mod.cls_blocks.{k}',valid)
    return linear(ln(cls,s,'mod.norm').squeeze(0),s,'mod.fc.0'),records if return_codes else h
