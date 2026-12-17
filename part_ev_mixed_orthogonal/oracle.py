"""Independent dense Cayley/full-network equations; no production math imports."""
import math
import torch
from torch.nn import functional as F

def transport(q,k,v,valid,theta,*,mode='cayley'):
    ys=[];records=[]
    for bi in range(len(valid)):
        outputs=[];heads=[];indices=torch.where(valid[bi])[0];n=len(indices)
        for hi in range(q.shape[1]):
            qa=q[bi,hi,indices];ka=k[bi,hi,indices];va=v[bi,hi,indices];r=qa.shape[-1]
            qa=qa.tanh();ka=ka.tanh()
            factor=torch.cat((qa-qa.mean(0),ka-ka.mean(0)),1)/math.sqrt(n)
            g0=torch.einsum('ia,ib->ab',factor,factor);h0=torch.einsum('ac,cb->ab',g0,g0)
            bound=(torch.sum(h0*h0)+1e-8)**.125;u=factor/bound
            j=torch.cat((torch.cat((torch.zeros(r,r,dtype=q.dtype),torch.eye(r,dtype=q.dtype)),1),
                         torch.cat((-torch.eye(r,dtype=q.dtype),torch.zeros(r,r,dtype=q.dtype)),1)),0).to(q.device)
            alpha=1.5/(1+(-theta[hi]).exp());s=alpha*(u@j@u.T);eye=torch.eye(n,device=q.device,dtype=q.dtype)
            if mode=='cayley':c=torch.linalg.solve(eye-s/2,eye+s/2);y=c@va;source=va;a=1.
            elif mode=='damped':
                mean=va.mean(0,keepdim=True);source=va-mean;a=1.1
                c=torch.linalg.solve(eye-(s-.2*eye)/2,eye+(s-.2*eye)/2);y=mean+c@source
            elif mode=='signed':c=eye+s;y=c@va;source=va;a=1.
            else:raise ValueError('Unknown independent control')
            gram=torch.einsum('ia,ib->ab',u,u);system=torch.eye(2*r,device=q.device,dtype=q.dtype)-alpha/(2*a)*(j@gram)
            rhs=j@(u.T@source);solution=torch.linalg.solve(system,rhs)
            def embed(x):return x.new_zeros((valid.shape[1],x.shape[-1])).index_copy(0,indices,x)
            outputs.append(embed(y));heads.append(dict(F=embed(factor),b=bound.reshape(1,1),U=embed(u),alpha=alpha.reshape(1,1),
                 G=gram,M=system,R=rhs,Z=solution,Y=embed(y),S=s,C=c,indices=indices))
        ys.append(torch.stack(outputs));records.append(heads)
    fields={key:torch.stack([torch.stack([h[key] for h in row]) for row in records]) for key in ('F','b','U','alpha','G','M','R','Z','Y')}
    fields['dense']=records
    return torch.stack(ys),fields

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
    ap=p+'.attn.attention';rp=ap+'.reference';n,b,_=x.shape;late=s[rp+'.in_proj_weight'].shape[0]==320
    h=6 if late else 8;info=None;input_x=torch.where(valid.T[...,None],x,0) if late else x
    q,k,v=F.linear(input_x,s[rp+'.in_proj_weight'],s[rp+'.in_proj_bias']).split((96,96,128) if late else (128,128,128),-1)
    q,k=[t.reshape(n,b,h,16).permute(1,2,0,3) for t in (q,k)];v=v.reshape(n,b,8,16).permute(1,2,0,3)
    a=(torch.einsum('bhid,bhjd->bhij',q*.25,k)+bias).masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1)
    ordinary=torch.einsum('bhij,bhjd->bhid',a,v[:,:h])
    if late:
        rq,rk=F.linear(input_x,s[ap+'.rotating_qk.weight']).split(16,-1)
        rq,rk=[t.reshape(n,b,2,8).permute(1,2,0,3) for t in (rq,rk)]
        rotated,info=transport(rq,rk,v[:,6:],valid,s[ap+'.theta'])
        info.update(q=rq,k=rk,v=v[:,6:],theta=s[ap+'.theta'],valid=valid)
        ordinary=torch.cat((ordinary,rotated),1)
    ordinary=F.linear(ordinary.permute(2,0,1,3).reshape(n,b,128),s[rp+'.out_proj.weight'],s[rp+'.out_proj.bias'])
    ev=torch.einsum('hod,bhid->bhio',s[ap+'.edge_projection'],torch.einsum('bhij,bdij->bhid',a,z))
    states=normalize(x.transpose(0,1));sp=ap+'.state'
    r=linear(states,s,sp+'.receiver');send=linear(states,s,sp+'.sender')
    g=linear(normalize(z.permute(0,2,3,1)),s,sp+'.edge')
    code=F.gelu(normalize(g+r[:,:,None]+send[:,None]+r[:,:,None]*send[:,None]))
    code=torch.where((valid[:,:,None]&valid[:,None,:])[...,None],code,0)
    state=torch.einsum('hor,bhir->bhio',s[sp+'.output'],torch.einsum('bhij,bijr->bhir',a,code))
    messages=ev+state
    if late:messages=torch.cat((messages,messages.new_zeros((b,2,n,16))),1)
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

def full(features,valid,s,raw_geometry,*,return_codes=False):
    n=features.shape[-1];h=bn(features,s,'mod.embed.input_bn').permute(2,0,1)
    for k in range(0,9,3):h=F.gelu(linear(ln(h,s,f'mod.embed.embed.{k}'),s,f'mod.embed.embed.{k+1}'))
    h=h.masked_fill(~valid.T[...,None],0);z,bias=pair(raw_geometry,s,n)
    z=z.masked_fill(~(valid[:,None,:,None]&valid[:,None,None,:]),0);states=[];codes={}
    for k in range(8):
        p=f'mod.blocks.{k}';out,info=attention(ln(h,s,p+'.pre_attn_norm'),s,p,valid,bias[k],z)
        out=(out.reshape(n,len(valid),8,16)*s[p+'.c_attn'][None,None,:,None]).transpose(-1,-2).reshape(n,len(valid),128)
        h=ln(out,s,p+'.post_attn_norm')+h
        f=F.gelu(linear(ln(h,s,p+'.pre_fc_norm'),s,p+'.fc1'))
        h=linear(ln(f,s,p+'.post_fc_norm'),s,p+'.fc2')+s[p+'.w_resid']*h;states.append(h)
        if info is not None:codes[k]=info
    cls=s['mod.cls_token'].expand(1,len(valid),128)
    for k in range(2):cls=class_block(h,cls,s,f'mod.cls_blocks.{k}',valid)
    return linear(ln(cls,s,'mod.norm').squeeze(0),s,'mod.fc.0'),codes if return_codes else states
