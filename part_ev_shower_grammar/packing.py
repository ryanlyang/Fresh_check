"""CPU-built immutable gather plans. No floating-point scatter reductions."""
from dataclasses import dataclass
import torch


def reduction_plan(dest, size):
    groups=[[] for _ in range(size)]
    for i,d in enumerate(dest):groups[d].append(i)
    width=1
    while width<max(map(len,groups),default=0):width*=2
    # The sentinel denotes an appended additive zero, never a real element.
    return torch.tensor([g+[len(dest)]*(width-len(g)) for g in groups],dtype=torch.long).reshape(size,width)


def grouped_sum(values,plan):
    zero=values.new_zeros((1,*values.shape[1:]))
    result=torch.cat((values,zero))[plan]
    while result.shape[1]>1:result=result[:,::2]+result[:,1::2]
    return result[:,0]


def indices(values):return torch.tensor(values,dtype=torch.long)


@dataclass
class Packed:
    data:dict
    scaffolds:list

    def to(self,device,non_blocking=False):
        def move(x):
            if isinstance(x,torch.Tensor):return x.to(device,non_blocking=non_blocking)
            if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
            if isinstance(x,list):return [move(v) for v in x]
            return x
        return Packed(move(self.data),self.scaffolds)

    def __getitem__(self,key):return self.data[key]

    def transfer(self,device):
        """Three bulk transfers (FP32, int64, bool), then immutable device views.

        Pin whole banks, not hundreds of tiny per-field tensors. Return explicit
        host owners so an asynchronous caller keeps every DMA source alive.
        """
        tensors={}
        def find(x):
            if isinstance(x,torch.Tensor):tensors[id(x)]=x
            elif isinstance(x,dict):
                for v in x.values():find(v)
            elif isinstance(x,list):
                for v in x:find(v)
        find(self.data);views={};owners=[]
        for dtype in (torch.float32,torch.int64,torch.bool):
            rows=[x for x in tensors.values() if x.dtype==dtype]
            if not rows:continue
            host=torch.cat([x.reshape(-1) for x in rows])
            if device.type=='cuda':host=host.pin_memory()
            owners.append(host);dest=host.to(device,non_blocking=device.type=='cuda');offset=0
            for x in rows:
                views[id(x)]=dest[offset:offset+x.numel()].view(x.shape);offset+=x.numel()
        if len(views)!=len(tensors):raise ValueError('Unexpected immutable metadata dtype')
        def replace(x):
            if isinstance(x,torch.Tensor):return views[id(x)]
            if isinstance(x,dict):return {k:replace(v) for k,v in x.items()}
            if isinstance(x,list):return [replace(v) for v in x]
            return x
        return Packed(replace(self.data),self.scaffolds),owners


def pack(scaffolds):
    B=len(scaffolds)
    if not B:raise ValueError('Empty tree batch')
    N=scaffolds[0].length;T=2*N-1
    if any(s.length!=N for s in scaffolds):raise ValueError('One trimmed length per batch required')
    nodes=[];internals=[];edges=[];roots=[];single=[];root_i=[];roots_internal=[];leaf_edges=[];bridge_edges=[]
    node_j=[];node_slot=[];phys=[];edgephys=[];nw=[];ew=[];members=[];energy=[];arity=[];diagnostic_groups={}
    initial_u=[];initial_e=[];mode_j=[];root_u=[];uvbase=0;evbase=0;phases={};mode_edges=[]
    for j,s in enumerate(scaffolds):
        valid=[i for i,m in enumerate(s.members) if m];node_map={v:len(nodes)+i for i,v in enumerate(valid)}
        internal=[i for i in valid if s.children[i]];mode_map={v:len(internals)+i for i,v in enumerate(internal)}
        roots.append(node_map[s.root]);single.append(not internal)
        nodes.extend((j,i) for i in valid);node_j.extend([j]*len(valid));node_slot.extend(valid)
        size=sum(s.valid)
        for i in valid:
            for label in (('arity_leaf' if not s.children[i] else 'arity_binary' if len(s.children[i])==2 else 'arity_multiway'),
                          'depth_le4' if s.depth[i]<=4 else 'depth_le16' if s.depth[i]<=16 else 'depth_gt16',
                          'size_le16' if size<=16 else 'size_le64' if size<=64 else 'size_gt64'):
                diagnostic_groups.setdefault(label,[]).append(node_map[i])
        phys.extend(s.physical[i] for i in valid);nw.extend(s.node_weights[i] for i in internal)
        internals.extend(node_map[i] for i in internal);mode_j.extend([j]*len(internal))
        arity.extend(len(s.children[i]) for i in internal)
        if hasattr(s,'member_bits'):
            import numpy as np
            bits=np.asarray(s.member_bits,dtype=np.uint64)
            bank=((bits[:,np.arange(N)//64]>>np.asarray(np.arange(N)%64,dtype=np.uint64)[None,:])&1).astype(np.float32)
            members.append(bank)
        else:members.append([[int(k in s.members[i]) for k in range(N)] for i in range(T)])
        energy.append(s.energy_weights)
        e=0
        for p in valid:
            for c in s.children[p]:
                eid=len(edges);edges.append((mode_map[p],node_map[c]));edgephys.append(s.edge_physical[e]);ew.append(s.edge_weights[e]);e+=1
                if c in mode_map:
                    bridge_edges.append(eid);mode_edges.append((mode_map[p],mode_map[c]))
                else:leaf_edges.append(eid)
        sch=s.schedule
        if internal:
            roots_internal.append(j);root_i.append(mode_map[s.root]);root_u.append(uvbase+sch.final_root_unary)
        initial_u.extend(range(uvbase,uvbase+len(internal)))
        initial_e.extend(range(evbase,evbase+max(0,len(internal)-1)))
        ibase=len(internals)-len(internal)
        for phase in sch.phases:
            events=phases.setdefault((phase['round'],phase['kind']),[])
            for row in phase['events']:
                r=dict(row,jet=j)
                for k in ('a','b','c'):
                    if r[k]>=0:r[k]+=ibase
                for k in ('ub','ua','uo'):
                    if r[k]>=0:r[k]+=uvbase
                for k in ('e1','e2','enew'):
                    if r[k]>=0:r[k]+=evbase
                events.append(r)
        uvbase+=sch.unary_versions;evbase+=sch.edge_versions
    I=len(internals);E=len(edges);V=len(nodes)
    d=dict(B=B,N=N,T=T,V=V,I=I,E=E,unary_versions=uvbase,edge_versions=evbase,
        node_jet=indices(node_j),node_slot=indices(node_slot),internal=indices(internals),roots=indices(roots),
        singleton=torch.tensor(single,dtype=torch.bool),single_jet=indices([j for j,v in enumerate(single) if v]),
        single_root=indices([r for r,s in zip(roots,single) if s]),root_physical=indices([roots[j] for j in roots_internal]),
        root_mode=indices(root_i),root_jet=indices(roots_internal),root_u=indices(root_u),
        mode_jet=indices(mode_j),edges=indices(edges).reshape(E,2),mode_edges=indices(mode_edges).reshape(-1,2),
        leaf_edges=indices(leaf_edges),bridge_edges=indices(bridge_edges),initial_u=indices(initial_u),initial_e=indices(initial_e),
        arity=indices(arity),physical=torch.from_numpy(__import__('numpy').asarray(phys,dtype='float32').reshape(V,16)),edge_physical=torch.from_numpy(__import__('numpy').asarray(edgephys,dtype='float32').reshape(E,8)),
        membership=torch.from_numpy(__import__('numpy').asarray(members,dtype='float32')),energy=torch.from_numpy(__import__('numpy').asarray(energy,dtype='float32')),
        node_weights=torch.tensor(nw,dtype=torch.float32),edge_weights=torch.tensor(ew,dtype=torch.float32),
        mode_reduce=reduction_plan(mode_j,B),node_reduce=reduction_plan(node_j,B),
        leaf_reduce=reduction_plan([edges[e][0] for e in leaf_edges],I),
        bridge_reduce=reduction_plan([mode_j[mode_edges[i][1]] for i in range(len(mode_edges))],B),
        edge_reduce=reduction_plan([mode_j[p] for p,c in edges],B),phases=[],
        diagnostic_groups={k:indices(v) for k,v in diagnostic_groups.items()})
    for key,events in sorted(phases.items(),key=lambda x:(x[0][0],x[0][1]!='rake')):
        r={k:indices([int(e[k]) for e in events]) for k in events[0]}
        r['kind']=key[1];r['round']=key[0];r['offset_reduce']=reduction_plan([e['jet'] for e in events],B)
        if key[1]=='rake':
            outs=sorted({e['uo'] for e in events});lookup={u:i for i,u in enumerate(outs)}
            representatives={e['uo']:e for e in events}
            r['sum']=reduction_plan([lookup[e['uo']] for e in events],len(outs))
            r['outputs']=indices(outs);r['parents']=indices([representatives[u]['ua'] for u in outs])
            r['update_reduce']=reduction_plan([representatives[u]['jet'] for u in outs],B)
        d['phases'].append(r)
    return Packed(d,scaffolds)
