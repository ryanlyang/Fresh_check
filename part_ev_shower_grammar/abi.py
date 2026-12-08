"""Standalone standard-library C ABI binding (also usable without PyTorch)."""
import ctypes as C
from pathlib import Path
from .geometry import Scaffold
from .schedule import Schedule,validate_schedule

class Event(C.Structure):
    _fields_=[(k,C.c_int32) for k in ('round','kind','b','a','c','ub','ua','uo','e1','e2','enew','o1','o2')]

class Tree(C.Structure):
    _fields_=[('abi',C.c_uint32),('size',C.c_uint32)]+[(k,C.c_int32) for k in
        ('n','used','root','internals','edges','events','mode_edges','unary_versions','final_root_unary')]+[
        ('parent',C.c_int32*255),('child_offsets',C.c_int32*256),('children',C.c_int32*254),
        ('depth',C.c_int32*255),('height',C.c_int32*255),('membership',(C.c_uint64*2)*255),
        ('vectors',(C.c_double*4)*255),('physical',(C.c_float*16)*255),('edge_physical',(C.c_float*8)*254),
        ('node_weights',C.c_float*255),('edge_weights',C.c_float*254),('energy_weights',C.c_float*128),
        ('schedule',Event*126),('mode_endpoints',(C.c_int32*2)*252)]+[(k,C.c_uint64) for k in
        ('distance_calls','heap_pushes','heap_pops','stale_pops','build_nanoseconds','schedule_nanoseconds')]

class Status(C.Structure):
    _fields_=[('abi',C.c_uint32),('size',C.c_uint32),('code',C.c_int32),('jet',C.c_int32),('message',C.c_char*512)]

class Library:
    def __init__(self,path):
        self.path=Path(path).resolve(strict=True);self.lib=C.CDLL(str(self.path))
        self.lib.shower_tree_size_v1.restype=C.c_uint64
        if self.lib.shower_tree_size_v1()!=C.sizeof(Tree):raise ValueError('C ABI structure size mismatch')
        self.call=self.lib.shower_tree_batch_v1
        self.call.argtypes=[C.c_uint32,C.c_uint32,C.c_int32,C.c_int32,C.POINTER(C.c_double),C.POINTER(C.c_uint8),
            C.POINTER(Tree),C.c_uint64,C.c_int32,C.POINTER(Status)];self.call.restype=C.c_int32
        self.validate_call=self.lib.shower_tree_validate_batch_v1
        self.validate_call.argtypes=[C.c_uint32,C.c_uint32,C.c_int32,C.POINTER(Tree),C.c_uint64,C.POINTER(Status)]
        self.validate_call.restype=C.c_int32

    def validate(self,trees):
        if not isinstance(trees,C.Array) or trees._type_ is not Tree or not 1<=len(trees)<=512:
            raise ValueError('Caller-owned native tree array required')
        status=Status()
        code=self.validate_call(1,C.sizeof(Tree),len(trees),trees,C.sizeof(trees),C.byref(status))
        if code:raise ValueError(f'Native packing validation {code} / jet {status.jet}: {status.message.decode()}')

    def arrays(self,vectors,mask,workers=4):
        import numpy as np
        v=np.ascontiguousarray(vectors,dtype=np.float64);m=np.ascontiguousarray(mask,dtype=np.uint8)
        if v.ndim!=3 or v.shape[2]!=4 or m.shape!=v.shape[:2]:raise ValueError('ABI requires B,N,4 and B,N')
        B,N=m.shape
        if not 1<=B<=512 or not 1<=N<=128:raise ValueError('ABI dimensions exceed contract')
        result=(Tree*B)();status=Status()
        code=self.call(1,C.sizeof(Tree),B,N,v.ctypes.data_as(C.POINTER(C.c_double)),m.ctypes.data_as(C.POINTER(C.c_uint8)),
                       result,C.sizeof(result),workers,C.byref(status))
        if code:raise ValueError(f'Scaffold ABI error {code} / jet {status.jet}: {status.message.decode()}')
        return result

    def lists(self,vectors,masks,workers=4):
        B=len(vectors);N=len(vectors[0]);flat=[x for jet in vectors for v in jet for x in v];mask=[int(x) for jet in masks for x in jet]
        if any(len(j)!=N for j in vectors) or len(flat)!=B*N*4 or len(mask)!=B*N or not 1<=B<=512 or not 1<=N<=128:raise ValueError('Malformed ABI input')
        v=(C.c_double*len(flat))(*flat);m=(C.c_uint8*len(mask))(*mask);out=(Tree*B)();status=Status()
        code=self.call(1,C.sizeof(Tree),B,N,v,m,out,C.sizeof(out),workers,C.byref(status))
        if code:raise ValueError(f'Scaffold ABI error {code} / jet {status.jet}: {status.message.decode()}')
        self.validate(out)
        return [decode(t) for t in out]


def decode(t,*,numpy=False):
    N=t.n;T=2*N-1
    if (t.abi!=1 or t.size!=C.sizeof(Tree) or not 1<=N<=128 or not N<=t.used<=T or not 0<=t.root<t.used
            or t.internals!=t.used-N or not 0<=t.edges<=2*N-2 or t.events!=max(0,t.internals-1)
            or not 0<=t.mode_edges<=max(0,2*t.internals-2)):
        raise ValueError('Invalid native output header')
    offsets=list(t.child_offsets[:T+1])
    if offsets[0]!=0 or offsets[-1]!=t.edges or offsets!=sorted(offsets):raise ValueError('Invalid native CSR offsets')
    integer_bits=[int(x[0])|(int(x[1])<<64) for x in t.membership[:T]]
    for i,bits in enumerate(integer_bits):
        if bits>>N or (i<N and bits not in (0,1<<i)) or (i>=t.used and bits):raise ValueError('Invalid native membership bits')
        children=list(t.children[offsets[i]:offsets[i+1]])
        if i<N and children:raise ValueError('Leaf cannot have children')
        if children:
            combined=0
            if len(children)<2:raise ValueError('Unary physical node')
            for c in children:
                if not 0<=c<i or not integer_bits[c] or t.parent[c]!=i or (combined&integer_bits[c]):raise ValueError('Native child/parent/partition bounds')
                combined|=integer_bits[c]
            if combined!=bits:raise ValueError('Native membership partition differs')
        if bits and i!=t.root and not N<=t.parent[i]<t.used:raise ValueError('Native parent outside used nodes')
        if (not bits or i==t.root) and t.parent[i]!=-1:raise ValueError('Root/padding sentinel differs')
    if numpy:
        import numpy as np
        arr=lambda a:np.ctypeslib.as_array(a)
    else:arr=lambda a:[list(x) if isinstance(x,C.Array) else x for x in a]
    bits=arr(t.membership)[:T]
    # Members are decoded for diagnostic oracles only. Production pack uses
    # compact bitsets and a vectorized bank, avoiding O(B*T*N) Python loops.
    members=[([0] if (int(lo)|int(hi)) else []) for lo,hi in bits] if numpy else [
        [i for i in range(N) if (int(t.membership[v][i//64])>>(i%64))&1] for v in range(T)]
    children=[list(t.children[t.child_offsets[i]:t.child_offsets[i+1]]) for i in range(T)]
    phases=[]
    for e in t.schedule[:t.events]:
        kind='rake' if e.kind==0 else 'compress'
        if e.kind not in (0,1):raise ValueError('Unknown native event kind')
        if not phases or (phases[-1]['round'],phases[-1]['kind'])!=(e.round,kind):phases.append(dict(round=e.round,kind=kind,events=[]))
        phases[-1]['events'].append({k:getattr(e,k) for k,_ in Event._fields_ if k not in ('round','kind')})
    schedule=Schedule(t.root-N if t.internals else -1,t.internals,[tuple(x) for x in t.mode_endpoints[:t.mode_edges]],
        phases,t.unary_versions,t.mode_edges,t.final_root_unary)
    validate_schedule(schedule,schedule.edges[:max(0,t.internals-1)])
    s=Scaffold(N,[bool(int(t.membership[i][i//64])>>(i%64)&1) for i in range(N)],children,list(t.parent[:T]),members,
        arr(t.vectors)[:T],t.root,arr(t.physical)[:T],arr(t.edge_physical)[:t.edges],list(t.depth[:T]),list(t.height[:T]),
        arr(t.node_weights)[:T],arr(t.edge_weights)[:t.edges],arr(t.energy_weights)[:N],schedule)
    s.member_bits=bits;s.counters={k:int(getattr(t,k)) for k in ('distance_calls','heap_pushes','heap_pops','stale_pops','build_nanoseconds','schedule_nanoseconds')}
    return s
