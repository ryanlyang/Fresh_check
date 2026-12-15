"""Independent exhaustive rooted-forest sums, with no determinant/solve imports."""
import itertools
import math
import torch


def enumerate_forests(w,q,v,f):
    n=len(q)
    if n>5 or w.shape!=(n,n) or bool((q<=0).any()):raise ValueError('Oracle positive-root graphs n<=5 only')
    edges=[(i,j) for i in range(n) for j in range(i+1,n) if float(w[i,j].detach())>0]
    logs=[];edge_events=[];root_events=[];assignments=[];same_components=[]
    for bits in itertools.product((False,True),repeat=len(edges)):
        # Independent component bookkeeping: do not use a production Laplacian.
        groups=[{i} for i in range(n)];selected=[];cycle=False
        for use,(i,j) in zip(bits,edges):
            if not use:continue
            left=next(g for g in groups if i in g);right=next(g for g in groups if j in g)
            if left is right:cycle=True;break
            groups.remove(left);groups.remove(right);groups.append(left|right);selected.append((i,j))
        if cycle:continue
        for roots in itertools.product(*[sorted(g) for g in groups]):
            terms=[w[i,j].log() for i,j in selected]+[q[r].log() for r in roots]
            logs.append(torch.stack(terms).sum())
            ee=torch.zeros_like(w);rr=torch.zeros_like(q);uu=torch.zeros_like(w);same=torch.zeros_like(w)
            for i,j in selected:ee[i,j]=ee[j,i]=1
            for group,root in zip(groups,roots):
                rr[root]=1
                for i in group:
                    uu[i,root]=1
                    for j in group:same[i,j]=1
            edge_events.append(ee);root_events.append(rr);assignments.append(uu);same_components.append(same)
    lw=torch.stack(logs);logz=lw.logsumexp(0);prob=(lw-logz).exp()
    ee=torch.stack(edge_events);rr=torch.stack(root_events);uu=torch.stack(assignments)
    p=(prob[:,None]*rr).sum(0);e=(prob[:,None,None]*ee).sum(0);u=(prob[:,None,None]*uu).sum(0)
    joints=(prob[:,None,None]*rr[:,:,None]*rr[:,None,:]).sum(0)
    joint=joints-torch.diag_embed(p);count=rr.sum(-1);m=(prob*count).sum()
    variance=(prob*(count-m).square()).sum();distinct=(prob*count*(count-1)).sum()
    entropy=-(prob*(lw-logz)).sum();degree=e.sum(-1)
    root_message=u@v;local_message=(p[:,None]*v+e@v)/(1+p+degree)[:,None]
    moment=f.T@joint@f/(distinct+1)
    nodes=torch.cat((v,root_message,local_message,p[:,None],(degree/(1+degree))[:,None]),-1)
    return dict(log_partition=logz,p=p,e=e,u=u,joint=joint,m=m,variance=variance,distinct=distinct,
        entropy=entropy,moment=moment,nodes=nodes,root_message=root_message,local_message=local_message,
        different_component=1-(prob[:,None,None]*torch.stack(same_components)).sum(0),
        states=len(logs),probabilities=prob,root_events=rr)


def reference_core(affinity,v,f,root_score,alpha_score,theta,features,valid,*constant_buffers):
    """Independent small-graph potential construction, sums and packed readout.

    The surrounding head supplies identical rounded projected inputs for mixed
    precision comparisons. No production potential/statistics helper is used.
    """
    device=affinity.device
    affinity,v,f,root_score,alpha_score,theta,features=[x.double().cpu() for x in (affinity,v,f,root_score,alpha_score,theta,features)]
    valid=valid.cpu();nodes=[];uppers=[];scalars=[];ps=[];qs=[];alphas=[]
    for b in range(len(valid)):
        ids=valid[b].nonzero().flatten();n=len(ids)
        if n>5:raise ValueError('Exhaustive reference core supports at most five valid nodes')
        a=affinity[b,ids].double();d=a/(a.square().sum(-1,keepdim=True)+.01).sqrt()
        x=features[b,ids].double();penalty=torch.zeros(n,n,device=x.device,dtype=x.dtype)
        for i in range(n):
            for j in range(n):
                angle=(x[i,0]-x[j,0]).square()+4*torch.sin((x[i,1]-x[j,1])/2).square()
                terms=torch.stack((angle/(.16+angle),(x[i,2]-x[j,2]).square()/4,(x[i,3]-x[j,3]).square()/4))
                penalty[i,j]=(4*theta.double().sigmoid()*terms).sum()
        alpha=2**(-3+11*alpha_score[b].double().sigmoid())
        ww=alpha*(1e-4+(1-1e-4)*(8*(d@d.T-penalty).tanh()).sigmoid())/max(n-1,1)
        ww=ww-torch.diag_embed(ww.diagonal());ww=(ww+ww.T)/2
        roots=.5+root_score[b,ids].double().sigmoid();q=roots/roots.mean()
        r=enumerate_forests(ww,q,v[b,ids].double(),f[b,ids].double())
        padded_nodes=v.new_zeros(valid.shape[1],98,dtype=torch.float64).index_copy(0,ids,r['nodes'])
        padded_p=v.new_zeros(valid.shape[1],dtype=torch.float64).index_copy(0,ids,r['p'])
        padded_q=torch.ones_like(padded_p).index_copy(0,ids,q)
        upper=torch.triu_indices(16,16,device=v.device)
        weights=torch.full((136,),math.sqrt(2.),dtype=torch.float64,device=v.device)
        vector=r['moment'][upper[0],upper[1]]*torch.where(upper[0]==upper[1],torch.ones_like(weights),weights)
        count=v.new_tensor(float(n),dtype=torch.float64);m=r['m'];dist=r['distinct'];effective=m*m/r['p'].square().sum()
        entropy=r['entropy']/((n-1)*math.log(n+1)) if n>1 else r['entropy']*0
        scalar=torch.stack(((count+1).log()/math.log(129),m/count,r['variance']/count,entropy,dist/(dist+1),effective/count))
        nodes.append(padded_nodes);uppers.append(vector);scalars.append(scalar);ps.append(padded_p);qs.append(padded_q);alphas.append(alpha)
    outputs=(torch.stack(nodes),torch.stack(uppers),torch.stack(scalars),torch.stack(ps),
             v.new_zeros(len(valid),13,dtype=torch.float64),torch.stack(qs).detach(),torch.stack(alphas).detach())
    return tuple(x.to(device) for x in outputs)
