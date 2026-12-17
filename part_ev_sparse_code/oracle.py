"""Independent tensor equations: no candidate math, masks, normalization or attention."""
import math
import torch
from torch.nn import functional as F

def positive_part(t):
    # Independent expanded polynomial with the two outer regions explicit.
    z=torch.where((t>0)&(t<.01),t,torch.zeros_like(t))
    return torch.where(t>=.01,t,200*z.square()-10000*z.pow(3))

def coding(x,w,rho,gamma,valid,*,gram=False,diagonal=False):
    # Explicit column dictionary, unlike the production row-linear program.
    d=torch.stack([row/torch.sqrt(torch.dot(row,row)+1e-6) for row in w],1)
    lam=1e-4+torch.logaddexp(rho,torch.zeros_like(rho));eta=.2/(1+torch.exp(-gamma))
    x=torch.where(valid.T[...,None],x,torch.zeros_like(x))
    a=torch.einsum('dk,nbd->nbk',d,x);t1=eta[0]*(a-lam);c1=positive_part(t1)
    reconstruction=torch.einsum('dk,nbk->nbd',d,c1)
    if gram or diagonal:
        g=torch.einsum('dk,dj->kj',d,d)
        feedback=a-(g.diag()*c1 if diagonal else torch.einsum('kj,nbj->nbk',g,c1))
    else:feedback=torch.einsum('dk,nbd->nbk',d,x-reconstruction)
    t2=c1+eta[1]*(feedback-lam);c2=positive_part(t2)
    c2=torch.where(valid.T[...,None],c2,torch.zeros_like(c2))
    return c2,dict(x=x,d=d.T,threshold=lam,steps=eta,a=a,t1=t1,c1=c1,reconstruction=reconstruction,feedback=feedback,t2=t2,c2=c2)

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
    for k in range(8):
        name=p+f'.heads.{k}';out=F.conv1d(stem,s[name+'.0.weight'],s[name+'.0.bias'])
        biases.append(scatter(F.gelu(bn(out,s,name+'.1'))))
    return scatter(stem),biases

def attention(x,s,p,valid,bias,z):
    ap=p+'.attn.attention';rp=ap+'.reference';n,b,_=x.shape
    q,k,v=F.linear(x,s[rp+'.in_proj_weight'],s[rp+'.in_proj_bias']).chunk(3,-1)
    q,k,v=[t.reshape(n,b,8,16).permute(1,2,0,3) for t in (q,k,v)]
    a=(torch.einsum('bhid,bhjd->bhij',q*.25,k)+bias).masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
    ordinary=torch.einsum('bhij,bhjd->bhid',a,v).permute(2,0,1,3).reshape(n,b,128)
    ordinary=F.linear(ordinary,s[rp+'.out_proj.weight'],s[rp+'.out_proj.bias'])
    ev=torch.einsum('hod,bhid->bhio',s[ap+'.edge_projection'],torch.einsum('bhij,bdij->bhid',a,z))
    states=normalize(x.transpose(0,1));sp=ap+'.state'
    r=linear(states,s,sp+'.receiver');send=linear(states,s,sp+'.sender')
    pairz=normalize(z.permute(0,2,3,1));g=linear(pairz,s,sp+'.edge')
    code=F.gelu(normalize(g+r[:,:,None]+send[:,None]+r[:,:,None]*send[:,None]))
    code=code.masked_fill(~(valid[:,:,None]&valid[:,None,:])[...,None],0)
    state=torch.einsum('hor,bhir->bhio',s[sp+'.output'],torch.einsum('bhij,bijr->bhir',a,code))
    extra=F.linear((ev+state).permute(2,0,1,3).reshape(n,b,128),s[rp+'.out_proj.weight'],None)
    return ordinary+extra*valid.T[...,None]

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

def full(features,valid,s,raw_geometry,*,return_codes=False):
    n=features.shape[-1];h=bn(features,s,'mod.embed.input_bn').permute(2,0,1)
    for k in range(0,9,3):h=F.gelu(linear(ln(h,s,f'mod.embed.embed.{k}'),s,f'mod.embed.embed.{k+1}'))
    h=h.masked_fill(~valid.T[...,None],0);z,bias=pair(raw_geometry,s,n)
    z=z.masked_fill(~(valid[:,None,:,None]&valid[:,None,None,:]),0);states=[];codes=[]
    for k in range(8):
        p=f'mod.blocks.{k}';out=attention(ln(h,s,p+'.pre_attn_norm'),s,p,valid,bias[k],z)
        out=(out.reshape(n,len(valid),8,16)*s[p+'.c_attn'][None,None,:,None]).transpose(-1,-2).reshape(n,len(valid),128)
        h=ln(out,s,p+'.post_attn_norm')+h
        cp=p+'.coding';code,info=coding(ln(h,s,p+'.pre_fc_norm'),s[cp+'.raw_dictionary'],s[cp+'.threshold_raw'],s[cp+'.step_raw'],valid)
        if return_codes:codes.append(info)
        update=linear(ln(code,s,p+'.post_fc_norm'),s,p+'.fc2').masked_fill(~valid.T[...,None],0)
        h=update+s[p+'.w_resid']*h;states.append(h)
    cls=s['mod.cls_token'].expand(1,len(valid),128)
    for k in range(2):cls=class_block(h,cls,s,f'mod.cls_blocks.{k}',valid)
    return (linear(ln(cls,s,'mod.norm').squeeze(0),s,'mod.fc.0'),codes if return_codes else states)
