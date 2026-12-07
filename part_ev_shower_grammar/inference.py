"""Exact differentiable batched tree contraction and log-domain reconstruction.

Only the CPU schedule loops over trees. Device work loops over <=16 phases and
bounded event chunks, never over individual jets, nodes or tree depth.
"""
from dataclasses import dataclass
import torch
from .packing import grouped_sum
from .observations import observe

CHUNK=1024


def chunks(fn,*values):
    if not values[0].shape[0]:return fn(*values)
    return torch.cat([fn(*(x[i:i+CHUNK] for x in values)) for i in range(0,len(values[0]),CHUNK)])


def orient(matrix,transpose):
    return torch.where(transpose[:,None,None].bool(),matrix.transpose(1,2),matrix)


def scalar_center(x):
    offset=x.flatten(1).mean(1)
    return x-offset.reshape(-1,*([1]*(x.ndim-1))),offset


@dataclass
class Posterior:
    logZ:torch.Tensor
    logq:torch.Tensor
    lognu:torch.Tensor
    logeta:torch.Tensor
    logxi:torch.Tensor


def infer(U,G,E,tree):
    """Unconstrained final potentials U[V,K], G[I,K,R], E[edges,R,K]."""
    p=tree;B,I,V=p['B'],p['I'],p['V'];K=U.shape[1];R=G.shape[2]
    if U.dtype not in (torch.float32,torch.float64) or G.dtype!=U.dtype or E.dtype!=U.dtype:
        raise ValueError('Inference requires common FP32 or oracle FP64')
    if tuple(G.shape)!=(I,K,R) or tuple(E.shape)!=(p['E'],R,K):raise ValueError('Malformed potentials')
    edges=p['edges'];le=p['leaf_edges'];be=p['bridge_edges'];offset=U.new_zeros(B)
    with torch.profiler.record_function('grammar.physical_collapse'):
        leaf=chunks(lambda e,u:torch.logsumexp(e+u[:,None,:],-1),E[le],U[edges[le,1]])
        unary=grouped_sum(leaf,p['leaf_reduce'])
        root_scores=U[p['root_physical']][:,:,None]+G[p['root_mode']]
        root_terms=torch.logsumexp(root_scores,1)
        unary=unary.index_copy(0,p['root_mode'],unary[p['root_mode']]+root_terms)
        bridge=chunks(lambda e,u,g:torch.logsumexp(e[:,:,:,None]+u[:,None,:,None]+g[:,None,:,:],2),
            E[be],U[edges[be,1]],G[p['mode_edges'][:,1]])
        unary,uoff=scalar_center(unary);bridge,eoff=scalar_center(bridge)
        observe('collapse',leaf,unary,bridge)
        offset=offset+grouped_sum(uoff,p['mode_reduce'])+grouped_sum(eoff,p['bridge_reduce'])
        ut=U.new_zeros(p['unary_versions'],R).index_copy(0,p['initial_u'],unary)
        wt=U.new_zeros(p['edge_versions'],R,R).index_copy(0,p['initial_e'],bridge)
        observe('offsets',offset,uoff,eoff)
        # Observe actual table operands even for an empty phase. Actual executed
        # branch coverage is separately required from profiler stage records.
        observe('rake',ut,wt);observe('compress',ut,wt)
    for phase in p['phases']:
        kind=phase['kind']
        with torch.profiler.record_function('grammar.'+kind):
            w1=orient(wt[phase['e1']],phase['o1']);ub=ut[phase['ub']]
            if kind=='rake':
                msg=chunks(lambda w,b:torch.logsumexp(w+b[:,None,:],2),w1,ub)
                new=ut[phase['parents']]+grouped_sum(msg,phase['sum'])
                new,off=scalar_center(new);ut=ut.index_copy(0,phase['outputs'],new)
                offset=offset+grouped_sum(off,phase['update_reduce'])
                observe('rake',msg,new,off)
            else:
                w2=orient(wt[phase['e2']],phase['o2'])
                new=chunks(lambda w,b,v:torch.logsumexp(w[:,:,:,None]+b[:,None,:,None]+v[:,None,:,:],2),w1,ub,w2)
                new,off=scalar_center(new);wt=wt.index_copy(0,phase['enew'],new)
                offset=offset+grouped_sum(off,phase['offset_reduce'])
                observe('compress',new,off)
    lognu=U.new_zeros(I,R);joints=U.new_zeros(p['edge_versions'],R,R)
    root_u=ut[p['root_u']]
    lognu=lognu.index_copy(0,p['root_mode'],torch.log_softmax(root_u,1))
    logZ=offset.index_copy(0,p['root_jet'],offset[p['root_jet']]+torch.logsumexp(root_u,1))
    observe('reverse',lognu,joints,logZ)
    # Reconstruct saved elimination conditionals from immutable version tables;
    # do not retain every historical whole-table tensor on the tape.
    for phase in reversed(p['phases']):
        with torch.profiler.record_function('grammar.reverse'):
            w1=orient(wt[phase['e1']],phase['o1']);ub=ut[phase['ub']]
            if phase['kind']=='rake':
                cond=torch.log_softmax(w1+ub[:,None,:],2)
                joint=lognu[phase['a']][:,:,None]+cond
                lognu=lognu.index_copy(0,phase['b'],torch.logsumexp(joint,1))
                joints=joints.index_copy(0,phase['e1'],orient(joint,phase['o1']))
            else:
                w2=orient(wt[phase['e2']],phase['o2'])
                def restore(w,b,v,j):
                    scores=w[:,:,:,None]+b[:,None,:,None]+v[:,None,:,:]
                    triple=j[:,:,None,:]+torch.log_softmax(scores,2)
                    j1=torch.logsumexp(triple,3);j2=torch.logsumexp(triple,1)
                    return torch.cat((j1.flatten(1),j2.flatten(1),torch.logsumexp(j1,1)),1)
                restored=chunks(restore,w1,ub,w2,joints[phase['enew']])
                j1=restored[:,:R*R].reshape(-1,R,R);j2=restored[:,R*R:2*R*R].reshape(-1,R,R)
                lognu=lognu.index_copy(0,phase['b'],restored[:,2*R*R:])
                joints=joints.index_copy(0,phase['e1'],orient(j1,phase['o1']))
                joints=joints.index_copy(0,phase['e2'],orient(j2,phase['o2']))
    with torch.profiler.record_function('grammar.reconstruction'):
        logq=U.new_zeros(V,K);logeta=U.new_zeros(I,K,R);logxi=U.new_zeros(p['E'],R,K)
        rooteta=lognu[p['root_mode']][:,None,:]+torch.log_softmax(root_scores,1)
        logeta=logeta.index_copy(0,p['root_mode'],rooteta)
        logq=logq.index_copy(0,p['root_physical'],torch.logsumexp(rooteta,2))
        leafxi=lognu[edges[le,0]][:,:,None]+torch.log_softmax(E[le]+U[edges[le,1]][:,None,:],2)
        logxi=logxi.index_copy(0,le,leafxi);logq=logq.index_copy(0,edges[le,1],torch.logsumexp(leafxi,1))
        def recover(e,u,g,j):
            scores=e[:,:,:,None]+u[:,None,:,None]+g[:,None,:,:]
            triple=j[:,:,None,:]+torch.log_softmax(scores,2)
            return torch.cat((torch.logsumexp(triple,1).flatten(1),torch.logsumexp(triple,3).flatten(1)),1)
        restored=chunks(recover,E[be],U[edges[be,1]],G[p['mode_edges'][:,1]],joints[p['initial_e']])
        eta=restored[:,:K*R].reshape(-1,K,R);xi=restored[:,K*R:].reshape(-1,R,K)
        logeta=logeta.index_copy(0,p['mode_edges'][:,1],eta);logxi=logxi.index_copy(0,be,xi)
        logq=logq.index_copy(0,edges[be,1],torch.logsumexp(eta,2))
        single_roots=p['single_root']
        logq=logq.index_copy(0,single_roots,torch.log_softmax(U[single_roots],1))
        logZ=logZ.index_copy(0,p['single_jet'],torch.logsumexp(U[single_roots],1))
        observe('reconstruction',logq,lognu,logeta,logxi);observe('posterior',logZ,logq,lognu,logeta,logxi)
    return Posterior(logZ,logq,lognu,logeta,logxi)


def health(posterior,tree):
    p=posterior;t=tree;edges=t['edges'];q=p.logq.exp();nu=p.lognu.exp();eta=p.logeta.exp();xi=p.logxi.exp()
    errors=[(x.flatten(1).sum(1)-1).abs() for x in (q,nu,eta,xi)]
    errors.extend([(eta.sum(2)-q[t['internal']]).abs().flatten(),(eta.sum(1)-nu).abs().flatten(),
        (xi.sum(2)-nu[edges[:,0]]).abs().flatten(),(xi.sum(1)-q[edges[:,1]]).abs().flatten()])
    finite=torch.stack([torch.isfinite(x).all() for x in (p.logZ,p.logq,p.lognu,p.logeta,p.logxi)]).all()
    maximum=torch.cat([x.reshape(-1) for x in errors]+[q.new_zeros(1)]).max()
    return finite & (maximum<=3e-5),maximum
