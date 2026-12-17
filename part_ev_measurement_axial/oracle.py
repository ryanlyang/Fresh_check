"""Independent dense equations. Imports no candidate computation helpers."""
import math
import torch
from torch.nn import functional as F

def ln(x,w=None,b=None):return F.layer_norm(x,(x.shape[-1],),w,b,1e-5)
def linear(x,s,name):return F.linear(x,s[name+'.weight'],s.get(name+'.bias'))
def affine_norm(x,s,name):return ln(x,s[name+'.weight'],s[name+'.bias'])
def drop(x,mask):return x if mask is None else x*mask/.9

def family(h,s,prefix,mask=None):
    b,n=h.shape[:2]
    q,k,v=linear(h,s,prefix+'.qkv').reshape(b,n,4,3,4,16).unbind(3)
    score=torch.einsum('bighd,bifhd->bihgf',q*.25,k)
    a=drop(score.softmax(-1),mask)
    out=torch.einsum('bihgf,bifhd->bighd',a,v).reshape(b,n,4,64)
    return linear(out,s,prefix+'.output')

def particle(h,z,bias,valid,s,prefix,mask=None,*,messages=True):
    b,n=h.shape[:2];qkv=[]
    for g in range(4):qkv.append(linear(h[:,:,g],s,prefix+f'.qkv.{g}').reshape(b,n,3,2,32))
    q,k,v=torch.stack(qkv,2).unbind(3)
    score=torch.einsum('bighd,bjghd->bghij',q/math.sqrt(32),k).reshape(b,8,n,n)+bias
    a=drop(score.masked_fill(~valid[:,None,None,:],-torch.inf).softmax(-1),mask)
    value=torch.einsum('btij,bjtd->btid',a,v.reshape(b,n,8,32))
    if messages:
        state=ln(h.reshape(b,n,256))
        receiver=linear(state,s,prefix+'.receiver');sender=linear(state,s,prefix+'.sender')
        edge=linear(ln(z),s,prefix+'.edge')
        r=F.gelu(ln(edge+receiver[:,:,None]+sender[:,None]+receiver[:,:,None]*sender[:,None]),approximate='none')
        r=r.masked_fill(~(valid[:,:,None]&valid[:,None,:])[...,None],0)
        evpool=torch.einsum('btij,bijc->btic',a,z)
        statepool=torch.einsum('btij,bijr->btir',a,r)
        value=value+torch.einsum('toc,btic->btio',s[prefix+'.ev'],evpool)
        value=value+torch.einsum('tor,btir->btio',s[prefix+'.state_output'],statepool)
    value=value.permute(0,2,1,3).reshape(b,n,4,64)
    out=torch.stack([linear(value[:,:,g],s,prefix+f'.output.{g}') for g in range(4)],2)
    return out.masked_fill(~valid[...,None,None],0)

def stage(h,z,bias,valid,s,prefix,masks=None):
    get=lambda name:None if masks is None else masks[name]
    ns=lambda h,name:torch.stack([affine_norm(h[:,:,g],s,prefix+f'.{name}.{g}') for g in range(4)],2).masked_fill(~valid[...,None,None],0)
    alpha=1/math.sqrt(24)
    u=(h+alpha*drop(family(ns(h,'family_norm'),s,prefix+'.family',get('family')),get('family_output'))).masked_fill(~valid[...,None,None],0)
    v=(u+alpha*drop(particle(ns(u,'particle_norm'),z,bias,valid,s,prefix+'.particle',get('particle')),get('particle_output'))).masked_fill(~valid[...,None,None],0)
    w=ns(v,'ffn_norm')
    hidden=torch.stack([F.gelu(linear(w[:,:,g],s,prefix+f'.ffn.{g}.0'),approximate='none') for g in range(4)],2)
    hidden=drop(hidden,get('ffn_activation'))
    out=torch.stack([linear(hidden[:,:,g],s,prefix+f'.ffn.{g}.1') for g in range(4)],2)
    return (v+alpha*drop(out,get('ffn_output'))).masked_fill(~valid[...,None,None],0)

def pair(raw,index,b,n,s,*,training=False):
    """Independent BN equations and list-based triangular scatter."""
    x=raw.T.unsqueeze(0);updates={}
    def sequence(x,prefix,indices):
        for i in indices:
            name=prefix+f'.{i}'
            if name+'.running_mean' in s:
                if training:
                    mean=x.mean((0,2));var=x.var((0,2),unbiased=False)
                    updates[name+'.running_mean']=.9*s[name+'.running_mean']+.1*mean
                    updates[name+'.running_var']=.9*s[name+'.running_var']+.1*x.var((0,2),unbiased=True)
                else:mean=s[name+'.running_mean'];var=s[name+'.running_var']
                x=(x-mean[None,:,None])/torch.sqrt(var[None,:,None]+1e-5)
                x=x*s[name+'.weight'][None,:,None]+s[name+'.bias'][None,:,None]
            elif name+'.weight' in s:x=F.conv1d(x,s[name+'.weight'],s[name+'.bias'])
            else:x=F.gelu(x,approximate='none')
        return x
    x=sequence(x,'pair.prefix',range(10))
    def scatter(value):
        slots={}
        for ordinal,(bb,ii,jj) in enumerate(zip(*index)):
            slots[int(bb),int(ii),int(jj)]=value[0,:,ordinal]
            slots[int(bb),int(jj),int(ii)]=value[0,:,ordinal]
        zero=value.new_zeros(value.shape[1])
        return torch.stack([torch.stack([torch.stack([slots.get((bb,i,j),zero) for j in range(n)]) for i in range(n)]) for bb in range(b)])
    z=scatter(x)
    bias=torch.stack([scatter(sequence(x,f'pair.heads.{h}',range(3))).permute(0,3,1,2) for h in range(8)])
    return z,bias,updates

def class_block(x,cls,s,prefix):
    # Independently reproduce native class-query and unusual head scaling layout.
    u=affine_norm(torch.cat((cls,x),0),s,prefix+'.pre_attn_norm')
    w=s[prefix+'.attn.in_proj_weight'];bias=s[prefix+'.attn.in_proj_bias']
    q=F.linear(cls,w[:128],bias[:128]);k=F.linear(u,w[128:256],bias[128:256]);v=F.linear(u,w[256:],bias[256:])
    b=x.shape[1];n=u.shape[0]
    q=q.reshape(1,b,8,16).permute(1,2,0,3);k=k.reshape(n,b,8,16).permute(1,2,0,3);v=v.reshape(n,b,8,16).permute(1,2,0,3)
    scores=(q*.25)@k.transpose(-1,-2)
    return q,k,v,scores

def readout(fused,valid,s):
    cls=s['cls_token'].expand(1,len(valid),128)+linear(valid.sum(-1,keepdim=True).to(fused.dtype)/128,s,'count_map')[None]
    x=fused.transpose(0,1)
    for i in range(2):
        p=f'cls_blocks.{i}'
        q,k,v,scores=class_block(x,cls,s,p)
        mask=torch.cat((torch.ones_like(valid[:,:1]),valid),1)
        a=scores.masked_fill(~mask[:,None,None,:],-torch.inf).softmax(-1)
        out=(a@v).permute(2,0,1,3).reshape(1,len(valid),128)
        out=linear(out,s,p+'.attn.out_proj')
        out=(out.reshape(1,len(valid),8,16)*s[p+'.c_attn'][None,None,:,None]).transpose(-1,-2).reshape(1,len(valid),128)
        out=affine_norm(out,s,p+'.post_attn_norm')+cls
        ff=F.gelu(linear(affine_norm(out,s,p+'.pre_fc_norm'),s,p+'.fc1'),approximate='none')
        ff=linear(affine_norm(ff,s,p+'.post_fc_norm'),s,p+'.fc2')
        cls=ff+s[p+'.w_resid']*out
    return linear(affine_norm(cls,s,'final_norm').squeeze(0),s,'classifier.0')

def geometry(vectors,valid):
    """Independent FP32 physical expression, native floors and ordinal order."""
    v=vectors.float();rows=[];indices=[]
    def pt(x):return x[:2].square().sum().sqrt()
    def y(x):return .5*torch.log(1+2*x[2]/(x[3]-x[2]).clamp(min=1e-20))
    with torch.no_grad():
        for b in range(len(valid)):
            for i in range(valid.shape[1]):
                for j in range(i+1):
                    if not (valid[b,i] and valid[b,j]):continue
                    a,c=v[b,:,i],v[b,:,j];dphi=(torch.atan2(a[1],a[0])-torch.atan2(c[1],c[0])+math.pi)%(2*math.pi)-math.pi
                    delta=((y(a)-y(c)).square()+dphi.square()).sqrt();minimum=torch.minimum(pt(a),pt(c));summed=a+c
                    rows.append(torch.stack(((minimum*delta).clamp(min=1e-8).log(),(minimum/(pt(a)+pt(c)).clamp(min=1e-8)).clamp(min=1e-8).log(),delta.clamp(min=1e-8).log(),(summed[3].square()-summed[:3].square().sum()).clamp(min=1e-8).log())))
                    indices.append((b,i,j))
    idx=torch.tensor(indices,device=v.device).T
    return torch.stack(rows),tuple(idx),valid.shape[1]

def full(points,features,vectors,valid,s,fixed_geometry,*,masks=None,training=False):
    # Literal partition/conditioning independent of inputs.py and model.py.
    a=torch.cat((features,points,vectors),1).transpose(1,2)
    a=torch.where(valid[...,None],a,0)
    c=(torch.asinh(a.double()/a.new_tensor([1.]*19+[20.]*4,dtype=torch.float64))@s['input_mixing'].double().T).to(features.dtype)
    groups=((0,1,2,3,4,15,16,17,18,19,20,21,22),(5,6,7,8,9,10),(11,12),(13,14))
    h=torch.stack([linear(F.gelu(linear(c[...,list(idx)],s,f'family_embed.{g}.0'),approximate='none'),s,f'family_embed.{g}.2') for g,idx in enumerate(groups)],2)
    h=(h+s['family_identity']).masked_fill(~valid[...,None,None],0)
    raw,index,n=fixed_geometry
    z,bias,_=pair(raw.to(features.dtype),index,len(valid),n,s,training=training)
    states=[]
    for i in range(8):
        h=stage(h,z,bias[i],valid,s,f'stages.{i}',None if masks is None else masks[i]);states.append(h)
    fused=F.gelu(linear(torch.cat([affine_norm(h[:,:,g],s,f'final_family_norm.{g}') for g in range(4)],-1),s,'fusion'),approximate='none').masked_fill(~valid[...,None],0)
    return readout(fused,valid,s),states,fused
