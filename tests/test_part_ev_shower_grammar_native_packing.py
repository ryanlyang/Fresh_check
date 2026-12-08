"""Exact legacy metadata oracle + active gradients; optional actual native ABI."""
import base64
from copy import deepcopy
import ctypes as C
import json
import os
from pathlib import Path
import random
import subprocess
import numpy as np
import pytest
import torch
from part_ev_shower_grammar.abi import Tree,decode
from part_ev_shower_grammar.geometry import build_reference
from part_ev_shower_grammar.packing import pack,reduction_plan as legacy_reduce
from part_ev_shower_grammar.native_packing import pack_native,reduction_plan,NativeScaffolds,VERSION
from part_ev_shower_grammar.features import GrammarHead
from part_ev_shower_grammar.inference import infer
from part_ev_shower_grammar.stress import comb


def encode(scaffolds):
    """Test-only independent Scaffold -> ABI encoder (not a production path)."""
    out=(Tree*len(scaffolds))()
    for t,s in zip(out,scaffolds):
        n=s.length;T=2*n-1;sch=s.schedule
        t.abi=1;t.size=C.sizeof(Tree);t.n=n;t.used=n+sch.vertices;t.root=s.root
        t.internals=sch.vertices;t.edges=sum(map(len,s.children));t.events=sum(len(p['events']) for p in sch.phases)
        t.mode_edges=sch.edge_versions;t.unary_versions=sch.unary_versions;t.final_root_unary=sch.final_root_unary
        for i in range(255):t.parent[i]=-1
        offset=0
        for i in range(T):
            t.parent[i]=s.parent[i];t.depth[i]=s.depth[i];t.height[i]=s.height[i];t.child_offsets[i]=offset
            for c in s.children[i]:t.children[offset]=c;offset+=1
            for c in s.members[i]:t.membership[i][c//64]|=1<<(c%64)
            for c,x in enumerate(s.vectors[i]):t.vectors[i][c]=x
            for c,x in enumerate(s.physical[i]):t.physical[i][c]=x
            t.node_weights[i]=s.node_weights[i]
        for i in range(T,256):t.child_offsets[i]=offset
        for i,x in enumerate(s.edge_weights):t.edge_weights[i]=x
        for i,x in enumerate(s.energy_weights):t.energy_weights[i]=x
        for i,row in enumerate(s.edge_physical):
            for c,x in enumerate(row):t.edge_physical[i][c]=x
        for i,row in enumerate(sch.edges):t.mode_endpoints[i][:]=row
        i=0
        for p in sch.phases:
            for e in p['events']:
                t.schedule[i].round=p['round'];t.schedule[i].kind=int(p['kind']=='compress')
                for name,value in e.items():setattr(t.schedule[i],name,int(value))
                i+=1
    return out


class FixtureValidator:
    """Offline tests retain all legacy validation; real C++ tested separately."""
    def __init__(self):self.calls=0
    def validate(self,trees):
        self.calls+=1
        for t in trees:decode(t,numpy=True)


def exact(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and a.shape==b.shape
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:exact(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):exact(x,y)
    else:assert a==b


def fixture(n,kind='random',batch=4):
    rng=random.Random(881+n);rows=[]
    for j in range(batch):
        raw=[[rng.uniform(-2,2) for _ in range(3)]+[5.] for _ in range(n)]
        mask=[True]*n
        if kind in ('tie','zero'):raw=[[1.,0,0,2.] if kind=='tie' else [0.,0,0,0.]]*n
        elif j%4==1:mask=[i==n-1 for i in range(n)]
        elif j%4==2:mask=[i==n-1 or i%3==0 for i in range(n)]
        rows.append((comb if kind=='comb' else build_reference)(raw,mask))
    return encode(rows)


@pytest.mark.parametrize('n',[1,2,3,17,63,64,65,97,128])
@pytest.mark.parametrize('kind',['random','tie','zero','comb'])
def test_exact_every_metadata_field(n,kind):
    trees=fixture(n,kind);validator=FixtureValidator();fast=pack_native(trees,validator)
    reference=pack([decode(t,numpy=True) for t in trees]);exact(fast.data,reference.data)
    assert validator.calls==1 and not fast.scaffolds.decoded
    assert fast.host_stats['packing_version']==VERSION
    for key in ('native_validation_seconds','packing_seconds'):assert fast.host_stats[key]>=0


@pytest.mark.parametrize('size,count',[(0,0),(1,0),(5,0),(1,127),(17,513),(512,65536)])
def test_stable_reductions_identical_to_legacy(size,count):
    rng=np.random.default_rng(13);dest=rng.integers(size,size=count).tolist() if count else []
    exact(reduction_plan(dest,size),legacy_reduce(dest,size))


def test_full_capacity_lifetimes_and_bulk_banks():
    tree=fixture(128,batch=1)[0];trees=(Tree*512)(*[tree]*512)
    p=pack_native(trees,FixtureValidator());reference=pack([decode(t,numpy=True) for t in trees])
    exact(p.data,reference.data)
    before=p['membership'].clone();other=pack_native(fixture(17),FixtureValidator())
    assert p['membership'].shape==(512,255,128) and other['N']==17
    assert torch.equal(p['membership'],before) and not p.scaffolds.decoded
    bulk,owners=p.transfer(torch.device('cpu'));exact(bulk.data,p.data)
    assert len(owners)==3 and bulk['membership'].data_ptr()!=p['membership'].data_ptr()
    assert bulk.scaffolds is p.scaffolds


@pytest.mark.parametrize('n,kind',[(1,'random'),(7,'random'),(17,'comb'),(65,'tie')])
def test_active_outputs_input_and_all_head_gradients(n,kind):
    torch.set_num_threads(1);torch.manual_seed(121);trees=fixture(n,kind)
    fast=pack_native(trees,FixtureValidator());old=pack([decode(t,numpy=True) for t in trees])
    head=GrammarHead();head.output.weight.data.normal_(std=.02);reference=deepcopy(head)
    H=torch.randn(len(trees),n,128,requires_grad=True);z=torch.randn(len(trees),128,requires_grad=True)
    a=head(H,z,fast);a.square().sum().backward();hg=H.grad.clone();zg=z.grad.clone();H.grad=None;z.grad=None
    b=reference(H,z,old);b.square().sum().backward()
    exact(a,b);exact(hg,H.grad);exact(zg,z.grad)
    for p,q in zip(head.parameters(),reference.parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all();exact(p.grad,q.grad)
    if n>1:
        assert H.grad.abs().max()>0
        assert all(p.grad.abs().max()>0 for p in head.parameters())


def test_lazy_scaffold_diagnostics_and_manual_comb_override():
    trees=fixture(7);lazy=NativeScaffolds(trees)
    assert not lazy.decoded
    a=lazy[1];assert list(lazy.decoded)==[1] and lazy[1] is a
    lazy[0]=a;assert lazy[0] is a and len(lazy)==4 and lazy[-1].root==trees[-1].root
    with pytest.raises(IndexError):lazy[4]
    assert len(lazy[:2])==2


def test_validation_cannot_be_skipped_and_invalid_reductions_rejected():
    class Reject:
        def validate(self,trees):raise ValueError('injected invalid schedule')
    with pytest.raises(ValueError,match='invalid schedule'):pack_native(fixture(3),Reject())
    with pytest.raises(ValueError):reduction_plan([-1],3)
    with pytest.raises(ValueError):reduction_plan([3],3)
    trees=fixture(3);trees[0].size=0
    with pytest.raises(ValueError):pack_native(trees,FixtureValidator())


def test_normal_async_telemetry_does_not_materialize_scaffolds():
    from part_ev_shower_grammar.async_tree import GeometryExecutor
    class FastFixture:
        def build(self,vectors,mask):
            trees=encode([build_reference(v.tolist(),m.tolist()) for v,m in zip(vectors,mask)])
            self.result=pack_native(trees,FixtureValidator());return self.result
    backend=FastFixture();owner=GeometryExecutor(backend)
    vectors=torch.tensor([[[1.,1.,1.],[0.,.1,.2],[0.,0.,0.],[2.,2.,2.]]]);mask=torch.ones(1,1,3,dtype=torch.bool)
    try:
        handle=owner.start(vectors,mask);handle.join();handle.close()
        assert not backend.result.scaffolds.decoded
        assert owner.last_stats['packing_version']==VERSION and owner.last_stats['internal_nodes']==2
    finally:owner.shutdown()


def test_full_backbone_active_two_forward_backward_parity():
    from part_ev_shower_grammar.model import build_model
    from part_ev_shower_grammar.verification import activate
    from part_ev_shower_grammar.runtime import fixed_batch,tensors
    class FixtureBackend:
        identity={'diagnostic_only':'independent_encoded_tree_fixture'}
        def __init__(self,fast):self.fast=fast
        def build(self,vectors,mask):
            native=encode([build_reference(v.tolist(),m.tolist()) for v,m in zip(vectors,mask)])
            return pack_native(native,FixtureValidator()) if self.fast else pack([decode(t,numpy=True) for t in native])
    torch.set_num_threads(1)
    torch.manual_seed(101);fast=build_model(trim=False,backend=FixtureBackend(True));activate(fast)
    torch.manual_seed(101);old=build_model(trim=False,backend=FixtureBackend(False));old.load_state_dict(fast.state_dict())
    first,_=tensors(fixed_batch(3,17),torch.device('cpu'));first[3][1,0,1::2]=False;first[3][2]=False;first[3][2,0,-1]=True
    second,_=tensors(fixed_batch(3,7),torch.device('cpu'))
    outputs=[];grads=[]
    try:
        for model in (old,fast):
            torch.manual_seed(491);model.train()
            a=model(*first);b=model(*second);(a.square().sum()+b.square().sum()).backward()
            outputs.append((a.detach(),b.detach()));grads.append({n:p.grad for n,p in model.named_parameters()})
        for a,b in zip(*outputs):exact(a,b)
        for name in grads[0]:
            assert grads[0][name] is not None and torch.isfinite(grads[1][name]).all();exact(grads[0][name],grads[1][name])
        assert fast.mod.geometry_executor.started==fast.mod.geometry_executor.completed==2
    finally:
        for model in (old,fast):model.mod.geometry_executor.shutdown()


def test_packing_probe_rejects_changed_value_dtype_shape_and_schedule():
    from part_ev_shower_grammar.packing_verification import exact_metadata
    p=pack_native(fixture(7),FixtureValidator())
    for mutate in ('value','dtype','shape','schedule'):
        bad=deepcopy(p.data)
        if mutate=='value':bad['node_jet'][0]+=1
        elif mutate=='dtype':bad['physical']=bad['physical'].double()
        elif mutate=='shape':bad['membership']=bad['membership'][:,:,:1]
        else:bad['phases'][0]['parents'][0]+=1
        with pytest.raises(ValueError,match='metadata changed'):exact_metadata(p.data,bad)


def test_executed_full_capacity_packing_admission_probe_interface():
    from part_ev_shower_grammar.packing_verification import run
    class OfflineLibrary(FixtureValidator):
        def arrays(self,vectors,masks,workers):
            # Test-only memoization of repeated synthetic inputs keeps the
            # independent slow geometric oracle out of this interface test's
            # critical path. No production cache is introduced.
            cache={};rows=[]
            for raw,mask in zip(vectors,masks):
                key=(raw.tobytes(),mask.tobytes())
                if key not in cache:cache[key]=build_reference(raw.tolist(),mask.tolist())
                rows.append(cache[key])
            return encode(rows)
    proof=run(OfflineLibrary())
    assert proof['passed'] and proof['exact_metadata'] and proof['full_batch']==512
    assert proof['cases']==[1,2,3,17,63,64,65,97,128]
    assert proof['full_batch_timing']['events']==512 and proof['lazy_diagnostics']


@pytest.mark.skipif(not os.environ.get('EVSG_TEST_WSL_LIB'),reason='Explicit existing WSL native library required')
@pytest.mark.parametrize('n',[1,3,17,128])
def test_real_native_array_fast_packing_and_compiled_validation(n):
    rng=random.Random(19);raw=[[[rng.uniform(-2,2) for _ in range(3)]+[5.] for _ in range(n)],[[1.,0.,0.,2.]]*n]
    masks=[[int(i%3==0 or i==n-1) for i in range(n)],[1]*n]
    root=Path(__file__).resolve().parents[1];linux='/mnt/'+root.drive[0].lower()+root.as_posix()[2:]
    result=subprocess.run(['wsl','-d','Ubuntu','--cd',linux,'--exec','python3','-B','-m',
        'part_ev_shower_grammar.native_smoke',os.environ['EVSG_TEST_WSL_LIB'],'--emit-fixture'],
        input=json.dumps(dict(vectors=raw,mask=masks)),text=True,capture_output=True,check=True)
    trees=(Tree*2).from_buffer_copy(base64.b64decode(result.stdout.strip()))
    p=pack_native(trees,FixtureValidator());old=pack([decode(t,numpy=True) for t in trees]);exact(p.data,old.data)
    # The standalone emitter validates with the actual new C++ function. This
    # final local comparison tests its real output through actual NumPy/Torch.
    assert p.host_stats['packing_version']==VERSION


@pytest.mark.skipif(not os.environ.get('EVSG_TEST_WSL_LIB'),reason='Explicit existing WSL native library required')
@pytest.mark.parametrize('kind',['random','tie','zero','comb'])
def test_compiled_validator_accepts_independent_python_scaffold_schedules(kind):
    root=Path(__file__).resolve().parents[1];linux='/mnt/'+root.drive[0].lower()+root.as_posix()[2:]
    trees=fixture(128,kind)
    argv=['wsl','-d','Ubuntu','--cd',linux,'--exec','python3','-B','-m','part_ev_shower_grammar.native_smoke',
          os.environ['EVSG_TEST_WSL_LIB'],'--validate-fixture']
    result=subprocess.run(argv,input=base64.b64encode(bytes(trees)).decode(),text=True,capture_output=True,check=True)
    assert json.loads(result.stdout)['passed'] is True


@pytest.mark.skipif(not os.environ.get('EVSG_TEST_WSL_LIB'),reason='Explicit existing WSL native library required')
@pytest.mark.parametrize('kind',['orientation','unary','root','phase','partition','alias','shortcut','final','csr'])
def test_compiled_validator_rejects_independent_corruptions(kind):
    trees=fixture(17,'comb');t=trees[0]
    if kind=='orientation':t.schedule[0].o1=1-t.schedule[0].o1
    elif kind=='unary':t.schedule[0].ub=-1
    elif kind=='root':t.root=-1
    elif kind=='phase':t.schedule[0].round=2147483647
    elif kind=='partition':t.membership[t.root][0]^=1
    elif kind=='alias':t.schedule[0].uo=0
    elif kind=='shortcut':t.mode_endpoints[0][0]=-1
    elif kind=='final':t.final_root_unary=-1
    elif kind=='csr':t.child_offsets[0]=-1
    root=Path(__file__).resolve().parents[1];linux='/mnt/'+root.drive[0].lower()+root.as_posix()[2:]
    result=subprocess.run(['wsl','-d','Ubuntu','--cd',linux,'--exec','python3','-B','-m','part_ev_shower_grammar.native_smoke',
        os.environ['EVSG_TEST_WSL_LIB'],'--validate-fixture'],input=base64.b64encode(bytes(trees)).decode(),
        text=True,capture_output=True)
    assert result.returncode!=0 and 'Native packing validation' in result.stderr
