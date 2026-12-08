"""Validated native-array -> immutable gather plans, without per-node Python.

No tree construction or floating-point reduction occurs here. The independent
abi.decode + packing.pack path remains the exact metadata oracle. Array scans
are jet-major and stable group ordering reproduces its pairwise summation tape.
"""
import ctypes as C
import time
import numpy as np
import torch
from .abi import Tree,decode
from .packing import Packed
from .native_packing_contract import PACKING_VERSION as VERSION


def tensor(values,dtype=np.int64):
    return torch.from_numpy(np.ascontiguousarray(values,dtype=dtype))


def reduction_plan(dest,size):
    """Same sentinel, next-power-of-two padding and input order as legacy."""
    dest=np.asarray(dest,dtype=np.int64)
    if dest.ndim!=1 or size<0 or (dest.size and (dest.min()<0 or dest.max()>=size)):
        raise ValueError('Invalid native reduction destinations')
    counts=np.bincount(dest,minlength=size)
    maximum=int(counts.max()) if size else 0
    width=1 << (max(1,maximum)-1).bit_length()
    plan=np.full((size,width),len(dest),dtype=np.int64)
    order=np.argsort(dest,kind='stable')
    starts=np.cumsum(counts)-counts
    columns=np.arange(len(dest))-np.repeat(starts,counts)
    plan[dest[order],columns]=order
    return torch.from_numpy(plan)


class NativeScaffolds:
    """Lazy diagnostic view only; normal production stats never decode trees.

    Each instance owns one caller-owned batch. Diagnostic comb substitution can
    override individual entries without altering native arrays or other forwards.
    """
    def __init__(self,trees):self.trees=trees;self.decoded={}
    def __len__(self):return len(self.trees)
    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        if index not in self.decoded:self.decoded[index]=decode(self.trees[index],numpy=True)
        return self.decoded[index]
    def __setitem__(self,index,value):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        self.decoded[index]=value


def pack_native(trees,library):
    """Always run compiled structural validation before indexing native arrays."""
    begin=time.monotonic();library.validate(trees);validated=time.monotonic()
    if not isinstance(trees,C.Array) or trees._type_ is not Tree:
        raise ValueError('Native tree storage required')
    a=np.ndarray((len(trees),),dtype=np.dtype(Tree),buffer=trees)
    B=len(a);N=int(a['n'][0]);T=2*N-1
    slots=np.arange(T)[None,:];jets=np.arange(B)
    bits=a['membership'][:,:T]
    valid=np.any(bits!=0,axis=2)
    internal=valid&(slots>=N)
    node_jet,node_slot=np.nonzero(valid);mode_jet,mode_slot=np.nonzero(internal)
    V=len(node_jet);I=len(mode_jet)
    node_map=np.cumsum(valid,dtype=np.int64).reshape(B,T)-1
    mode_map=np.cumsum(internal,dtype=np.int64).reshape(B,T)-1
    counts=a['internals'].astype(np.int64);edge_counts=a['edges'].astype(np.int64)
    ubases=np.cumsum(a['unary_versions'],dtype=np.int64)-a['unary_versions']
    ebases=np.cumsum(a['mode_edges'],dtype=np.int64)-a['mode_edges']
    ibases=np.cumsum(counts)-counts
    singleton=counts==0;root_jets=jets[~singleton]
    roots=node_map[jets,a['root']];root_modes=mode_map[root_jets,a['root'][~singleton]]
    arities=np.diff(a['child_offsets'][:,:T+1],axis=1)
    arity=arities[internal].astype(np.int64)
    edge_jet,edge_slot=np.nonzero(np.arange(254)[None,:]<edge_counts[:,None])
    child=a['children'][edge_jet,edge_slot]
    parents=np.repeat(np.arange(I),arity)
    edges=np.stack((parents,node_map[edge_jet,child]),axis=1)
    bridge=child>=N;leaf_edges=np.flatnonzero(~bridge);bridge_edges=np.flatnonzero(bridge)
    mode_edges=np.stack((parents[bridge],mode_map[edge_jet[bridge],child[bridge]]),axis=1)
    initial_u=ubases[mode_jet]+np.arange(I)-ibases[mode_jet]
    originals=np.maximum(counts-1,0)
    original_jet=np.repeat(jets,originals)
    original_base=np.cumsum(originals)-originals
    initial_e=ebases[original_jet]+np.arange(len(original_jet))-original_base[original_jet]
    # Bounded chunks avoid a full B*T*N uint64 temporary (128 MiB at capacity).
    membership=np.empty((B,T,N),dtype=np.float32)
    columns=np.arange(N);shifts=(columns%64).astype(np.uint64)
    for lo in range(0,B,32):
        chunk=np.right_shift(bits[lo:lo+32,:,columns//64],shifts)
        np.bitwise_and(chunk,np.uint64(1),out=chunk)
        membership[lo:lo+32]=chunk
    d=dict(B=B,N=N,T=T,V=V,I=I,E=len(edges),
        unary_versions=int(a['unary_versions'].sum()),edge_versions=int(a['mode_edges'].sum()),
        node_jet=tensor(node_jet),node_slot=tensor(node_slot),internal=tensor(node_map[internal]),roots=tensor(roots),
        singleton=tensor(singleton,np.bool_),single_jet=tensor(jets[singleton]),single_root=tensor(roots[singleton]),
        root_physical=tensor(roots[~singleton]),root_mode=tensor(root_modes),root_jet=tensor(root_jets),
        root_u=tensor(ubases[~singleton]+a['final_root_unary'][~singleton]),
        mode_jet=tensor(mode_jet),edges=tensor(edges),mode_edges=tensor(mode_edges),
        leaf_edges=tensor(leaf_edges),bridge_edges=tensor(bridge_edges),initial_u=tensor(initial_u),initial_e=tensor(initial_e),
        arity=tensor(arity),physical=tensor(a['physical'][:,:T][valid],np.float32),
        edge_physical=tensor(a['edge_physical'][edge_jet,edge_slot],np.float32),
        membership=tensor(membership,np.float32),energy=tensor(a['energy_weights'][:,:N],np.float32),
        node_weights=tensor(a['node_weights'][mode_jet,mode_slot],np.float32),
        edge_weights=tensor(a['edge_weights'][edge_jet,edge_slot],np.float32),
        mode_reduce=reduction_plan(mode_jet,B),node_reduce=reduction_plan(node_jet,B),
        leaf_reduce=reduction_plan(parents[~bridge],I),bridge_reduce=reduction_plan(mode_jet[mode_edges[:,1]],B),
        edge_reduce=reduction_plan(mode_jet[parents],B),phases=[],diagnostic_groups={})
    # Only the fixed <=32 phase inventory is a Python loop; no per-node/event
    # Python dictionaries, adjacency sets, schedule replay or per-jet conversion.
    schedule=a['schedule'];event_valid=np.arange(126)[None,:]<a['events'][:,None]
    for rnd in range(16):
        for kind in (0,1):
            j,e=np.nonzero(event_valid&(schedule['round']==rnd)&(schedule['kind']==kind))
            if not len(j):continue
            event=schedule[j,e];arrays={}
            for key in ('b','a','c','ub','ua','uo','e1','e2','enew','o1','o2'):
                value=event[key].astype(np.int64)
                if key in ('a','b','c'):value=np.where(value>=0,value+ibases[j],value)
                elif key in ('ub','ua','uo'):value=np.where(value>=0,value+ubases[j],value)
                elif key in ('e1','e2','enew'):value=np.where(value>=0,value+ebases[j],value)
                arrays[key]=value
            arrays['jet']=j
            phase={key:tensor(value) for key,value in arrays.items()}
            phase.update(kind='rake' if kind==0 else 'compress',round=rnd,offset_reduce=reduction_plan(j,B))
            if kind==0:
                outputs,inverse=np.unique(arrays['uo'],return_inverse=True)
                # Legacy dict representatives use the LAST event per output.
                _,reverse_first=np.unique(arrays['uo'][::-1],return_index=True)
                representative=len(j)-1-reverse_first
                phase.update(sum=reduction_plan(inverse,len(outputs)),outputs=tensor(outputs),
                    parents=tensor(arrays['ua'][representative]),update_reduce=reduction_plan(j[representative],B))
            d['phases'].append(phase)
    size=valid[:,:N].sum(1);node_arity=arities[valid];depth=a['depth'][:,:T][valid]
    strata={'arity_leaf':node_arity==0,'arity_binary':node_arity==2,'arity_multiway':node_arity>2,
        'depth_le4':depth<=4,'depth_le16':(depth>4)&(depth<=16),'depth_gt16':depth>16,
        'size_le16':size[node_jet]<=16,'size_le64':(size[node_jet]>16)&(size[node_jet]<=64),'size_gt64':size[node_jet]>64}
    d['diagnostic_groups']={key:tensor(np.flatnonzero(mask)) for key,mask in strata.items() if mask.any()}
    result=Packed(d,NativeScaffolds(trees));result.owner=trees
    result.host_stats=dict(build_nanoseconds=int(a['build_nanoseconds'].sum()),
        schedule_nanoseconds=int(a['schedule_nanoseconds'].sum()),internal_nodes=I,
        multiway_fraction=float(np.count_nonzero(arity>2))/max(1,I),
        maximum_height=int(a['height'][jets,a['root']].max()),
        maximum_contraction_rounds=int(schedule['round'][event_valid].max()+1) if event_valid.any() else 0,
        zero_energy_jets=int(np.count_nonzero(a['vectors'][jets,a['root'],3]==0)),
        zero_energy_internal=int(np.count_nonzero(a['vectors'][mode_jet,mode_slot,3]==0)),
        packing_version=VERSION,native_validation_seconds=validated-begin,
        packing_seconds=time.monotonic()-validated)
    return result
