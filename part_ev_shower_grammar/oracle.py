"""Independent, deliberately serial physical-tree references; never production."""
import itertools
import torch
from .inference import Posterior


def inside_outside(U,G,E,tree):
    qs=[];nus=[];etas=[];xis=[];zs=[];vbase=ibase=ebase=0
    for scaffold in tree.scaffolds:
        nodes=[i for i,m in enumerate(scaffold.members) if m];intern=[i for i in nodes if scaffold.children[i]]
        nm={i:vbase+k for k,i in enumerate(nodes)};im={i:ibase+k for k,i in enumerate(intern)}
        edges=[(p,c) for p in nodes for c in scaffold.children[p]];em={e:ebase+k for k,e in enumerate(edges)}
        inside={};msg={};modes={}
        for v in nodes:
            if not scaffold.children[v]:inside[v]=U[nm[v]]
            else:
                modes[v]=sum((msg[(v,c)] for c in scaffold.children[v]),torch.zeros_like(G[im[v],0]))
                inside[v]=U[nm[v]]+torch.logsumexp(G[im[v]]+modes[v][None,:],1)
            if scaffold.parent[v]>=0:
                p=scaffold.parent[v];msg[p,v]=torch.logsumexp(E[em[p,v]]+inside[v][None,:],1)
        z=torch.logsumexp(inside[scaffold.root],0);zs.append(z);outside={scaffold.root:torch.zeros_like(U[0])}
        pending=[scaffold.root];eta={};xi={};nu={}
        while pending:
            v=pending.pop()
            if scaffold.children[v]:
                eta[v]=outside[v][:,None]+U[nm[v]][:,None]+G[im[v]]+modes[v][None,:]-z
                nu[v]=torch.logsumexp(eta[v],0)
                for c in scaffold.children[v]:
                    # Explicit sibling sum, not subtraction of a child's message.
                    other=sum((msg[v,s] for s in scaffold.children[v] if s!=c),torch.zeros_like(modes[v]))
                    parent_mode=torch.logsumexp(outside[v][:,None]+U[nm[v]][:,None]+G[im[v]],0)+other
                    outside[c]=torch.logsumexp(parent_mode[:,None]+E[em[v,c]],0)
                    xi[v,c]=parent_mode[:,None]+E[em[v,c]]+inside[c][None,:]-z
                    pending.append(c)
        qs.extend(outside[v]+inside[v]-z for v in nodes);nus.extend(nu[v] for v in intern)
        etas.extend(eta[v] for v in intern);xis.extend(xi[e] for e in edges)
        vbase+=len(nodes);ibase+=len(intern);ebase+=len(edges)
    K=U.shape[1];R=G.shape[2]
    stack=lambda values,shape:torch.stack(values) if values else U.new_empty(shape)
    return Posterior(torch.stack(zs),stack(qs,(0,K)),stack(nus,(0,R)),stack(etas,(0,K,R)),stack(xis,(0,R,K)))


def enumerate_assignments(U,G,E,tree):
    if tree['B']!=1 or tree['V']+tree['I']>12:raise ValueError('Tiny independent enumeration only')
    K=U.shape[1];R=G.shape[2];V=tree['V'];I=tree['I'];edges=tree['edges'].tolist();internal=tree['internal'].tolist()
    assignments=list(itertools.product(*([range(K)]*V+[range(R)]*I)))
    energy=[]
    for a in assignments:
        value=sum(U[v,a[v]] for v in range(V))
        value=value+sum((G[i,a[v],a[V+i]] for i,v in enumerate(internal)),U.new_zeros(()))
        value=value+sum((E[e,a[V+p],a[c]] for e,(p,c) in enumerate(edges)),U.new_zeros(()))
        energy.append(value)
    energies=torch.stack(energy);z=torch.logsumexp(energies,0);lp=energies-z
    def marginal(positions,sizes):
        return torch.stack([torch.logsumexp(lp[[j for j,a in enumerate(assignments) if all(a[p]==v for p,v in zip(positions,values))]],0)
            for values in itertools.product(*(range(s) for s in sizes))]).reshape(sizes)
    q=torch.stack([marginal([v],[K]) for v in range(V)])
    nu=torch.stack([marginal([V+i],[R]) for i in range(I)]) if I else U.new_empty(0,R)
    eta=torch.stack([marginal([v,V+i],[K,R]) for i,v in enumerate(internal)]) if I else U.new_empty(0,K,R)
    xi=torch.stack([marginal([V+p,c],[R,K]) for p,c in edges]) if edges else U.new_empty(0,R,K)
    return Posterior(z[None],q,nu,eta,xi)


def oracle_head(head,H,z,tree,*,brute=False):
    """Slow per-node/edge feature + direct weighted readout reference.

    Deliberately no membership bmm, packed reduction plans, contraction or
    vectorized marginal readout. Used only in tiny correctness fixtures.
    """
    from torch.nn import functional as F
    from .packing import pack
    results=[]
    for j,s in enumerate(tree.scaffolds):
        p=pack([s]).to(H.device);nodes=[i for i,m in enumerate(s.members) if m]
        internal=[v for v in nodes if s.children[v]];nm={v:i for i,v in enumerate(nodes)};im={v:i for i,v in enumerate(internal)}
        h=H[j].float().masked_fill(~torch.tensor(s.valid,device=H.device)[:,None],0)
        h=F.layer_norm(h,(128,),eps=1e-5);L=F.gelu(head.leaf(h))
        features=[]
        for v in nodes:
            members=s.members[v];mean=L[members].float().mean(0)
            energy=L.new_tensor([s.energy_weights[i] for i in members]).float();den=energy.sum()
            weighted=sum((L[i].float()*energy[k] for k,i in enumerate(members)),torch.zeros_like(mean))/den.clamp_min(1e-12)
            weighted=torch.where(den>1e-12,weighted,mean)
            inputs=torch.cat((mean,weighted,L.new_tensor(s.physical[v]).float()))
            encoded=head.node2(F.gelu(head.node1(inputs)))
            features.append(F.layer_norm(encoded.float(),(64,),eps=1e-5))
        f=torch.stack(features)
        def c1(x):return x-x.mean(-1,keepdim=True)
        def c2(x):return x-x.mean(-1,keepdim=True)-x.mean(-2,keepdim=True)+x.mean((-1,-2),keepdim=True)
        U=torch.stack([c1(head.unary(f[nm[v]]).float().tanh()) for v in nodes])
        G=torch.stack([c2(head.compatibility(f[nm[v]]).float().tanh().view(8,8)) for v in internal]) if internal else U.new_empty(0,8,8)
        edges=[(v,c) for v in nodes for c in s.children[v]];edge_pot=[]
        for e,(v,c) in enumerate(edges):
            x=torch.cat((f[nm[v]],f[nm[c]],f.new_tensor(s.edge_physical[e])))
            edge_pot.append(c2(head.edge2(F.gelu(head.edge1(x))).float().tanh().view(8,8))/len(s.children[v])**.5)
        E=torch.stack(edge_pot) if edges else U.new_empty(0,8,8)
        posterior=enumerate_assignments(U,G,E,p) if brute else inside_outside(U,G,E,p)
        q=posterior.logq.exp();nu=posterior.lognu.exp();eta=posterior.logeta.exp();xi=posterior.logxi.exp()
        pooled_eta=U.new_zeros(8,8);pooled_xi=U.new_zeros(8,8);state=U.new_zeros(8,32);mode=U.new_zeros(8,32)
        node_mi=U.new_zeros(());edge_mi=U.new_zeros(())
        for i,v in enumerate(internal):
            physical=F.layer_norm(F.gelu(head.physical(f.new_tensor(s.physical[v])).float()),(32,),eps=1e-5)
            w=s.node_weights[v];pooled_eta=pooled_eta+w*eta[i]
            state=state+w*q[nm[v]][:,None]*physical[None,:];mode=mode+w*nu[i][:,None]*physical[None,:]
            node_mi=node_mi+w*(eta[i]*(posterior.logeta[i]-posterior.logq[nm[v]][:,None]-posterior.lognu[i][None,:])).sum()
        for e,(v,c) in enumerate(edges):
            w=s.node_weights[v]/len(s.children[v]);pooled_xi=pooled_xi+w*xi[e]
            edge_mi=edge_mi+w*(xi[e]*(posterior.logxi[e]-posterior.lognu[im[v]][:,None]-posterior.logq[nm[c]][None,:])).sum()
        summary=torch.cat((z[j].float(),q[nm[s.root]],pooled_eta.flatten(),pooled_xi.flatten(),state.flatten(),mode.flatten(),
            (node_mi/2.0794415416798357)[None],(edge_mi/2.0794415416798357)[None]))
        delta=c1(head.output(F.gelu(head.fusion(summary)).float()))
        results.append(delta*bool(internal))
    return torch.stack(results)
