"""Independent explicit sums and dense channel/spatial kernels (small proofs).

No production basis, geometry, measure, filter, block or reduction helper is
imported. Dense pair-channel kernels belong only to bounded diagnostic cases.
"""
import math
import torch
from torch.nn import functional as F

def basis(points,a=8,m=16):
    x=2/math.pi*torch.atan(points[...,0]/.3)
    powers=[torch.ones_like(x),x]
    for i in range(2,8):powers.append(x**i)
    polynomials=[powers[0],x,2*powers[2]-1,4*powers[3]-3*x,8*powers[4]-8*powers[2]+1,
        16*powers[5]-20*powers[3]+5*x,32*powers[6]-48*powers[4]+18*powers[2]-1,
        64*powers[7]-112*powers[5]+56*powers[3]-7*x]
    y=torch.stack([polynomials[i]*(1 if i==0 else math.sqrt(2)) for i in range(a)],-1)
    phase=[torch.ones_like(x)]
    for k in range(1,m+1):phase.extend([math.sqrt(2)*torch.cos(k*points[...,1]),math.sqrt(2)*torch.sin(k*points[...,1])])
    return y[...,None]*torch.stack(phase,-1)[...,None,:]

def weights(score,energy,mask):
    count=mask.sum(-1).to(score.dtype);g=.5+torch.sigmoid(score)
    u=mask.to(score.dtype)/count[:,None]
    total=torch.where(mask,energy,0).sum(-1)
    weighted=torch.where(mask,energy*g,0).sum(-1)
    e=torch.where(mask,.25/count[:,None]+.75*(energy*g+1/count[:,None])/(weighted[:,None]+1),0)
    stats=torch.stack((count/128,torch.log1p(total/20),torch.log1p(weighted/20),1/e.square().sum(-1)/count),-1)
    return torch.stack((u,e),1),stats

def coefficients(psi,z,mu):
    # Literal particle sums, rather than the production batched matrix path.
    b,n,a,f=psi.shape;measure=[]
    for s in range(2):
        etas=[]
        for ia in range(a):
            modes=[]
            for jf in range(f):
                weight=mu[:,s,:]*psi[:,:,ia,jf]
                modes.append((weight[...,None]*z).sum(1))
            etas.append(torch.stack(modes,1))
        measure.append(torch.stack(etas,1))
    return torch.stack(measure,1)

def channel_matrices(U,D,R,I):
    a=R.shape[-1];c=U.shape[1]
    real=torch.einsum('sir,smrab,srj->smabij',U,R,D)
    identity=torch.eye(a,device=U.device,dtype=U.dtype)[None,None,:,:,None,None]*torch.eye(c,device=U.device,dtype=U.dtype)
    return real+identity,torch.einsum('sir,smrab,srj->smabij',U,I,D)

def filter_dense(coeff,U,D,R,I):
    real,imag=channel_matrices(U,D,R,I)
    zero=torch.einsum('sabij,dsbj->dsai',real[:,0],coeff[:,:,:,0])
    cosine,sine=coeff[:,:,:,1::2],coeff[:,:,:,2::2]
    rc=torch.einsum('smabij,dsbmj->dsami',real[:,1:],cosine)
    ic=torch.einsum('smabij,dsbmj->dsami',imag,sine)
    rs=torch.einsum('smabij,dsbmj->dsami',real[:,1:],sine)
    iss=torch.einsum('smabij,dsbmj->dsami',imag,cosine)
    return torch.cat((zero.unsqueeze(3),torch.stack((rc+ic,rs-iss),4).flatten(3,4)),3)

def exchange(points,z,mu,U,D,R,I):
    psi=basis(points,R.shape[-1],I.shape[1]);c=coefficients(psi,z,mu)
    filtered=filter_dense(c,U,D,R,I);a,f=psi.shape[-2:]
    result=torch.zeros((*points.shape[:2],2,z.shape[-1]),device=z.device,dtype=z.dtype)
    for ia in range(a):
        for jf in range(f):result=result+psi[:,:,ia,jf,None,None]*filtered[:,None,:,ia,jf,:]
    return result/(a*f),c,filtered

def spatial(points,z,mu,U,D,R,I):
    """Exactly the declared K_ij, with the negative imaginary sine sign."""
    if points.shape[1]>7 or z.shape[-1]>8:raise ValueError('Dense spatial oracle is a tiny diagnostic only')
    a=R.shape[-1];m=I.shape[1];real,imag=channel_matrices(U,D,R,I)
    y=basis(points,a,0).squeeze(-1);result=[]
    for i in range(points.shape[1]):
        pieces=[]
        for j in range(points.shape[1]):
            phase=points[:,i,1]-points[:,j,1]
            modes=[real[:,0].unsqueeze(0).expand(len(points),-1,-1,-1,-1,-1)]
            for k in range(1,m+1):
                modes.append(2*(real[:,k][None]*torch.cos(k*phase)[:,None,None,None,None,None]
                    -imag[:,k-1][None]*torch.sin(k*phase)[:,None,None,None,None,None]))
            bank=torch.stack(modes,0).sum(0)
            kernel=torch.einsum('da,db,dsabij->dsij',y[:,i],y[:,j],bank)/(a*(2*m+1))
            pieces.append(mu[:,:,j,None]*torch.einsum('dsij,dj->dsi',kernel,z[:,j]))
        result.append(torch.stack(pieces,0).sum(0))
    return torch.stack(result,1)

def local(points,z,valid):
    rows=[]
    for i in range(points.shape[1]):
        ws=[];values=[]
        for j in range(points.shape[1]):
            d=(points[:,i,0]-points[:,j,0])**2+4*torch.sin((points[:,i,1]-points[:,j,1])/2)**2
            w=torch.where(valid[:,i]&valid[:,j],(1-d/.04).clamp_min(0)**3,0)
            if i==j:w=w*0
            ws.append(w);values.append(w[:,None]*(z[:,j,1:]-z[:,i,1:]))
        rows.append(torch.stack(values,0).sum(0)/(1+torch.stack(ws,0).sum(0))[:,None])
    return torch.stack(rows,1)

def norm(x,gain):return x/(x.square().mean(-1,keepdim=True)+1e-5).sqrt()*gain
def linear(x,state,prefix):return F.linear(x,state[prefix+'.weight'],state[prefix+'.bias'])

def model(ordinary,momentum,valid,state,*,depth=12,masks=None,return_states=False):
    x=torch.where(valid[...,None],ordinary,0);p=torch.where(valid[...,None],momentum,0)
    h=linear(F.gelu(linear(torch.cat((x,torch.asinh(p/20)),-1),state,'embed1'),approximate='none'),state,'embed2')
    h=torch.where(valid[...,None],h,0);traces=[]
    for i in range(depth):
        prefix=f'blocks.{i}.';row={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        n=norm(h,row['norm1.gain']);value=torch.cat((torch.ones_like(n[...,:1]),torch.tanh(linear(n,row,'value'))),-1)
        value=torch.where(valid[...,None],value,0);mu,stats=weights(linear(n,row,'score').squeeze(-1),p[...,3],valid)
        field,c,filtered=exchange(x[...,17:19],value,mu,row['field.U'],row['field.D'],row['field.theta_R'],row['field.theta_I'])
        field=torch.where(valid[...,None,None],field,0)
        contrast=local(x[...,17:19],value,valid)
        message=linear(torch.cat((field.flatten(-2),contrast,stats[:,None].expand(-1,h.shape[1],-1)),-1),row,'fusion')
        if masks is not None:message=message*masks[i][0]
        h=torch.where(valid[...,None],h+message/math.sqrt(2*depth),0)
        n=norm(h,row['norm2.gain']);hidden=F.gelu(linear(n,row,'up'),approximate='none')*linear(n,row,'gate')
        update=linear(hidden,row,'down')
        if masks is not None:update=update*masks[i][1]
        h=torch.where(valid[...,None],h+update/math.sqrt(2*depth),0)
        traces.append(dict(coefficients=c,filtered=filtered,returned=field,local=contrast,mu=mu,statistics=stats))
    raw_h=h;h=norm(h,state['final_norm.gain']);mu,stats=weights(linear(h,state,'final_score').squeeze(-1),p[...,3],valid)
    pooled=torch.cat([torch.stack([mu[:,s,j,None]*h[:,j] for j in range(h.shape[1])],0).sum(0) for s in range(2)]+[stats],-1)
    logits=linear(F.gelu(linear(pooled,state,'classifier1'),approximate='none'),state,'classifier2')
    return (logits,raw_h,mu,stats,traces) if return_states else logits
