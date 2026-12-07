"""Stdlib-only independent native/oracle checks. Also runs under existing WSL."""
import argparse
import ctypes as C
import json
import math
import random
from .abi import Library,Tree,Status
from .geometry import build_reference

def run(path):
    lib=Library(path);rng=random.Random(982);cases=[]
    for n in (1,2,3,8,17,64,128):
        raw=[[rng.uniform(-2,2) for _ in range(3)]+[5.] for _ in range(n)]
        cases.extend([(raw,[1]*n),([[1.,0.,0.,2.]]*n,[1]*n),([[0.,0.,0.,0.]]*n,[1]*n)])
        if n>1:cases.append((raw,[int(i==n-1) for i in range(n)]))
    near=[[math.cos(a),math.sin(a),0.,2.] for a in (0.,5e-7,1e-6,1.)]
    cases.extend([(near,[1]*4),([[1.,0,0,2.],[1.,0,0,2.],[0.,1,0,2.],[1.,0,0,2.]],[1,1,1,0])])
    def close(a,b):
        if isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b):close(x,y)
        else:assert math.isclose(a,b,rel_tol=3e-7,abs_tol=3e-7),(a,b)
    max_calls=0
    for raw,mask in cases:
        got=lib.lists([raw],[mask])[0];ref=build_reference(raw,mask)
        assert list(map(sorted,got.members))==list(map(sorted,ref.members))
        for field in ('root','parent','children','depth','height','schedule'):
            assert getattr(got,field)==getattr(ref,field),field
        for field in ('vectors','physical','edge_physical','node_weights','edge_weights','energy_weights'):
            close(getattr(got,field),getattr(ref,field))
        assert got.counters['distance_calls']<=2*len(raw)**2
        max_calls=max(max_calls,got.counters['distance_calls'])
    # Thread-count repeatability and immutable caller-owned outputs.
    raw,mask=cases[-4]
    a=lib.lists([raw]*7,[mask]*7,1);b=lib.lists([raw]*7,[mask]*7,4)
    assert [x.schedule for x in a]==[x.schedule for x in b]
    for x,y in zip(a,b):assert x.members==y.members and x.vectors==y.vectors
    # Compare by mapped constituent membership, not arbitrary duplicate IDs.
    for raw,mask in cases:
        order=list(range(len(raw)));rng.shuffle(order)
        base=lib.lists([raw],[mask])[0];other=lib.lists([[raw[i] for i in order]],[[mask[i] for i in order]])[0]
        left={tuple(sorted(m)):i for i,m in enumerate(base.members) if m}
        right={tuple(sorted(order[j] for j in m)):i for i,m in enumerate(other.members) if m}
        assert left.keys()==right.keys()
        for key,i in left.items():
            j=right[key];close(base.physical[i],other.physical[j]);close(base.vectors[i],other.vectors[j])
            assert {tuple(sorted(base.members[c])) for c in base.children[i]}=={tuple(sorted(order[k] for k in other.members[c])) for c in other.children[j]}
    saved=[list(v) for v in a[0].vectors];lib.lists([near],[[1]*4]);assert a[0].vectors==saved
    for raw,mask in [([[float('nan'),0,0,1]],[1]),([[0,0,0,-1]],[1]),([[0,0,0,0]],[0])]:
        try:lib.lists([raw],[mask]);raise AssertionError('Invalid input accepted')
        except ValueError:pass
    status=Status();out=Tree();v=(C.c_double*4)(0,0,0,1);m=(C.c_uint8*1)(1)
    assert lib.call(1,C.sizeof(Tree),1,1,v,m,C.pointer(out),1,1,C.byref(status))==1
    return dict(passed=True,cases=len(cases),abi_bytes=C.sizeof(Tree),max_distance_calls=max_calls,
                heap_oracle_parity=True,thread_repeatability=True,capacity_errors=True,permutation=True,
                child_exchange=True,near_ties=True,duplicates=True,holes=True,immutable_outputs=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('library');a.add_argument('--emit-fixture',action='store_true');args=a.parse_args()
    if args.emit_fixture:
        import sys,base64
        row=json.load(sys.stdin);vectors=row['vectors'];masks=row['mask'];B=len(vectors);N=len(vectors[0]);lib=Library(args.library)
        vf=[x for jet in vectors for v in jet for x in v];mf=[int(x) for jet in masks for x in jet]
        v=(C.c_double*len(vf))(*vf);m=(C.c_uint8*len(mf))(*mf);out=(Tree*B)();status=Status()
        code=lib.call(1,C.sizeof(Tree),B,N,v,m,out,C.sizeof(out),4,C.byref(status))
        if code:raise ValueError(status.message.decode())
        print(base64.b64encode(bytes(out)).decode())
    else:print(json.dumps(run(args.library),sort_keys=True))
