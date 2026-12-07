"""Independent slow FP64 geometric oracle. Not the production backend."""
from dataclasses import dataclass
import math
from .schedule import make_schedule

EPS=1e-6

def kinematics(v):
    px,py,pz,energy=v
    pt=math.sqrt(max(px*px+py*py,0.))
    y=.5*(math.log(max(energy+pz,EPS))-math.log(max(energy-pz,EPS)))
    phi=math.atan2(py,px) if px*px+py*py>EPS*EPS else 0.
    mass=math.sqrt(max(energy*energy-px*px-py*py-pz*pz,0.))
    if not all(math.isfinite(x) for x in (pt,y,phi,mass)):raise ValueError('Geometry overflow')
    return pt,y,phi,mass

def wrapped(a):return math.atan2(math.sin(a),math.cos(a))
def distance(a,b):return (a[1]-b[1])**2+wrapped(a[2]-b[2])**2

@dataclass
class Scaffold:
    length:int
    valid:list
    children:list
    parent:list
    members:list
    vectors:list
    root:int
    physical:list
    edge_physical:list
    depth:list
    height:list
    node_weights:list
    edge_weights:list
    energy_weights:list
    schedule:object

def describe(vectors,valid,children,parent,members,root):
    n=len(valid);T=2*n-1;ids=[i for i,m in enumerate(members) if m];leaves=[i for i in range(n) if valid[i]]
    kin=[kinematics(v) if members[i] else (0.,0.,0.,0.) for i,v in enumerate(vectors)]
    depth=[0]*T;height=[0]*T;pending=[root]
    while pending:
        i=pending.pop()
        for c in children[i]:depth[c]=depth[i]+1;pending.append(c)
    for i in ids:
        if children[i]:height[i]=1+max(height[c] for c in children[i])
    total_pt=sum(kin[i][0] for i in sorted(leaves,key=lambda i:(vectors[i][3],*vectors[i][:3])))
    eroot=vectors[root][3];num=len(leaves);physical=[[0.]*16 for _ in range(T)]
    internal=[i for i in ids if children[i]];total_internal_energy=sum(vectors[i][3] for i in internal)
    node_weights=[0.]*T
    for i in internal:node_weights[i]=.5/len(internal)+.5*vectors[i][3]/total_internal_energy if total_internal_energy>0 else 1/len(internal)
    edges=[];edge_features=[];edge_weights=[]
    for i in ids:
        count=len(members[i]);arity=len(children[i]);pt,y,phi,mass=kin[i]
        fraction=pt/total_pt if total_pt>0 else count/num
        child_probs=[vectors[c][3]/vectors[i][3] if vectors[i][3]>0 else len(members[c])/count for c in children[i]]
        entropy=-sum(p*math.log(p) for p in child_probs if p>0)/math.log(arity) if arity else 0.
        physical[i]=[math.log(min(1.,max(math.exp(-12),fraction))),math.log1p(mass),
            math.asinh(y-kin[root][1]),math.sin(wrapped(phi-kin[root][2])),math.cos(wrapped(phi-kin[root][2])),
            math.log1p(count)/math.log(129),math.log1p(depth[i])/math.log(128),math.log1p(height[i])/math.log(128),
            math.log1p(arity)/math.log(129),float(not arity),vectors[i][3]/eroot if eroot>0 else count/num,
            math.log1p(max((distance(kin[c],kin[i]) for c in children[i]),default=0.)),entropy,
            mass/(vectors[i][3]+EPS),sum(p*p for p in child_probs),float(arity>2)]
        for c in children[i]:
            edges.append((i,c));pc=len(members[c])/count
            leafpt_c=sum(kin[j][0] for j in members[c]);leafpt_i=sum(kin[j][0] for j in members[i])
            edge_features.append([vectors[c][3]/vectors[i][3] if vectors[i][3]>0 else pc,
                leafpt_c/leafpt_i if leafpt_i>0 else pc,pc,math.asinh(kin[c][1]-y),
                math.sin(wrapped(kin[c][2]-phi)),math.cos(wrapped(kin[c][2]-phi)),
                math.log1p(distance(kin[c],kin[i])),kin[c][3]/(vectors[i][3]+EPS)])
            edge_weights.append(node_weights[i]/arity)
    mode_map={node:i for i,node in enumerate(internal)}
    mode_edges=[(mode_map[p],mode_map[c]) for p,c in edges if c in mode_map]
    keys=[tuple(sorted((vectors[j][3],*vectors[j][:3]) for j in members[i])) for i in internal]
    schedule=make_schedule(len(internal),mode_edges,mode_map.get(root,-1),keys)
    q=[vectors[i][3]/eroot if eroot>0 and valid[i] else 1/num if valid[i] else 0. for i in range(n)]
    return Scaffold(n,valid,children,parent,members,vectors,root,physical,edge_features,depth,height,
                    node_weights,edge_weights,q,schedule)

def build_reference(raw,mask):
    n=len(raw)
    if not 1<=n<=128 or len(mask)!=n:raise ValueError('Scaffold length must be 1..128')
    T=2*n-1;valid=list(map(bool,mask));vectors=[[0.]*4 for _ in range(T)]
    children=[[] for _ in range(T)];parent=[-1]*T;members=[[] for _ in range(T)]
    for i in range(n):
        if not valid[i]:continue
        if len(raw[i])!=4 or not all(math.isfinite(x) for x in raw[i]) or raw[i][3]<0:raise ValueError('Invalid physical input')
        vectors[i]=[0. if float(x)==0 else float(x) for x in raw[i]];members[i]=[i]
    active=[i for i in range(n) if valid[i]]
    if not active:raise ValueError('Empty jet')
    key=lambda node:tuple(sorted((vectors[j][3],*vectors[j][:3]) for j in members[node]))
    next_node=n
    while len(active)>1:
        kin={i:kinematics(vectors[i]) for i in active}
        pairs=[(distance(kin[a],kin[b]),a,b) for pos,a in enumerate(active) for b in active[pos+1:]]
        minimum=min(d for d,a,b in pairs);band=minimum+2**-40*max(1.,minimum)
        components={i:i for i in active}
        def find(i):
            while components[i]!=i:i=components[i]
            return i
        for d,a,b in pairs:
            if d<=band:components[find(a)]=find(b)
        grouped={}
        for i in active:grouped.setdefault(find(i),[]).append(i)
        groups=sorted([g for g in grouped.values() if len(g)>1],key=lambda g:tuple(sorted(t for i in g for t in key(i))))
        merged=set();created=[]
        for group in groups:
            i=next_node;next_node+=1;children[i]=sorted(group,key=lambda j:(key(j),j))
            ordered=sorted([j for c in group for j in members[c]],key=lambda j:(vectors[j][3],*vectors[j][:3],j))
            members[i]=ordered
            vectors[i]=[sum(vectors[j][c] for j in ordered) for c in range(4)]
            for c in group:parent[c]=i;merged.add(c)
            created.append(i)
        active=[i for i in active if i not in merged]+created
    return describe(vectors,valid,children,parent,members,active[0])
