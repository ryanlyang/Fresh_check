"""Exact helper-decision tests and labelled CPU/controller fixtures, never A100 admission."""
from contextlib import contextmanager
import heapq
import itertools
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import List,Tuple
import textwrap
import pytest
from tests.test_part_ev_relational_prefix_diagnostic import P,S,fixture,local,ROOT

H=local('part_ev_relational_partitioner_fix')


class Node:
    def __init__(self,order):self.order=order;self.users={}


def helper_source():
    return ('def solve_min_cut(node_info, is_fusible, start_nodes, max_range):\n'
        +textwrap.indent(H.ORIGINAL,'    ')+'\n    return find_first_unfusible(start_nodes, max_range)\n')


def functions(source=None):
    source=helper_source() if source is None else source
    scope=dict(__name__='labelled_CPU_fixture',heapq=heapq,List=List,Tuple=Tuple,fx=SimpleNamespace(Node=Node))
    exec(compile(source,'<synthetic_reviewed_helper>','exec'),scope)
    original=scope['solve_min_cut'];fixed,proof=H.replacement(original,source)
    return original,fixed,scope,proof


def info(nodes):
    return SimpleNamespace(get_fw_order=lambda n:n.order,is_required_fw=lambda n:n in nodes)


def graph(count,edges):
    nodes=[Node(n) for n in range(count)];fusible={}
    for (a,b),state in edges.items():
        if state:
            nodes[a].users[nodes[b]]=None;fusible[nodes[a],nodes[b]]=state==1
    return nodes,lambda a,b:fusible[a,b]


def test_every_small_DAG_start_set_range_and_edge_fusibility_has_same_decision():
    original,fixed,_,_=functions();pairs=list(itertools.combinations(range(4),2));cases=0
    # Every edge is absent, fusible or unfusible; every nonempty start subset and
    # every range is exercised. Comparing complete returned decisions preserves
    # the heuristic rather than disabling it or only comparing model logits.
    for states in itertools.product((0,1,2),repeat=len(pairs)):
        nodes,fuse=graph(4,dict(zip(pairs,states)));ni=info(nodes)
        for bits in range(1,16):
            starts=[n for n in nodes if bits & (1<<n.order)]
            for bound in range(4):
                assert fixed(ni,fuse,starts,bound)==original(ni,fuse,starts,bound)
                cases+=1
    assert cases==43740


def test_random_larger_DAG_decisions_and_required_forward_filter():
    original,fixed,_,_=functions();rng=random.Random(4102)
    for _ in range(250):
        count=rng.randrange(5,16)
        nodes,fuse=graph(count,{p:rng.choices((0,1,2),(7,2,1))[0] for p in itertools.combinations(range(count),2)})
        required={n for n in nodes if rng.random()<.8};ni=info(required)
        starts=rng.sample(nodes,rng.randrange(1,count+1));bound=rng.randrange(count)
        assert fixed(ni,fuse,starts,bound)==original(ni,fuse,starts,bound)


def test_shared_user_reached_with_different_fusibility_keeps_both_states():
    original,fixed,_,_=functions();nodes,fuse=graph(4,{(0,2):1,(1,2):2})
    assert fixed(info(nodes),fuse,nodes[:2],3)==original(info(nodes),fuse,nodes[:2],3)==2


def test_reconvergent_graph_removes_duplicate_work_without_a_timing_claim():
    original,fixed,scope,_=functions();count=18
    nodes,fuse=graph(count,{p:1 for p in itertools.combinations(range(count),2)})
    class Heap:
        def __init__(self):self.pushes=0
        def heappush(self,*a):self.pushes+=1;return heapq.heappush(*a)
        heappop=staticmethod(heapq.heappop)
    h=Heap();scope['heapq']=h
    assert original(info(nodes),fuse,[nodes[0]],count-1)==count-1
    old=h.pushes;h.pushes=0
    assert fixed(info(nodes),fuse,[nodes[0]],count-1)==count-1
    assert old==2**17 and h.pushes<=count**2 and old>100*h.pushes


@pytest.mark.parametrize('fault',['different_helper','extra_helper','wrong_parent','loaded_code'])
def test_unreviewed_source_or_loaded_code_cannot_receive_guard(fault):
    source=helper_source();original,_,_,_=functions(source)
    if fault=='different_helper':source=source.replace('return max_range','return max_range + 1')
    if fault=='extra_helper':source+='\ndef find_first_unfusible():\n    return 0\n'
    if fault=='wrong_parent':source=source.replace('def solve_min_cut','def unexpected')
    if fault=='loaded_code':
        altered=helper_source().replace('return find_first_unfusible(start_nodes, max_range)',
            'return find_first_unfusible(start_nodes, max_range) + 1')
        scope=dict(original.__globals__);exec(compile(altered,original.__code__.co_filename,'exec'),scope)
        original=scope['solve_min_cut']
    with pytest.raises(ValueError):H.replacement(original,source)


@pytest.mark.parametrize('failure',[False,True])
def test_scope_restores_function_even_on_backend_failure_and_never_writes_install(tmp_path,monkeypatch,failure):
    raw=b'labelled installed source fixture';path=tmp_path/'partitioners.py';path.write_bytes(raw)
    original,fixed,_,proof=functions();module=SimpleNamespace(solve_min_cut=original)
    monkeypatch.setitem(H.CORE_POLICY,'installed_source_sha256',H.sha(raw))
    monkeypatch.setattr(H,'installed',lambda:(module,path,original,fixed,dict(proof)))
    before=path.read_bytes()
    if failure:
        with pytest.raises(RuntimeError,match='compiler fixture'):
            with H.overlay() as record:
                assert module.solve_min_cut is fixed
                raise RuntimeError('compiler fixture')
    else:
        with H.overlay() as record:assert module.solve_min_cut is fixed
    assert module.solve_min_cut is original and record['restored'] and record['installed_source_unchanged']
    assert path.read_bytes()==before


def test_overlay_detects_unexpected_replacement_but_restores_original(tmp_path,monkeypatch):
    path=tmp_path/'partitioners.py';path.write_bytes(b'fixture');original,fixed,_,proof=functions()
    module=SimpleNamespace(solve_min_cut=original)
    monkeypatch.setitem(H.CORE_POLICY,'installed_source_sha256',H.sha(path.read_bytes()))
    monkeypatch.setattr(H,'installed',lambda:(module,path,original,fixed,dict(proof)))
    with pytest.raises(ValueError,match='overlay'):
        with H.overlay():module.solve_min_cut=lambda:None
    assert module.solve_min_cut is original


def test_actual_unreviewed_local_runtime_rejects_instead_of_claiming_remote_fix():
    import torch
    from torch._functorch import partitioners
    original=partitioners.solve_min_cut
    # Local CPU Torch is deliberately not the frozen A100 runtime.
    assert torch.__version__!=H.POLICY['torch']
    with pytest.raises(ValueError,match='Unreviewed partitioner'):H.attest()
    assert partitioners.solve_min_cut is original


def test_reviewed_version_strings_do_not_admit_changed_source(tmp_path,monkeypatch):
    import torch
    from torch._functorch import partitioners
    original=partitioners.solve_min_cut;path=tmp_path/'torch/_functorch/partitioners.py'
    path.parent.mkdir(parents=True);path.write_bytes(b'changed installed source fixture')
    monkeypatch.setattr(H.sys,'version_info',(3,10,21))
    monkeypatch.setattr(H.sys,'prefix',str(tmp_path))
    monkeypatch.setattr(torch,'__version__',H.POLICY['torch'])
    monkeypatch.setattr(H.importlib.metadata,'version',lambda name:H.POLICY['triton'])
    monkeypatch.setattr(partitioners,'__file__',str(path))
    with pytest.raises(ValueError,match='source hash changed'):H.attest()
    assert partitioners.solve_min_cut is original and path.read_bytes()==b'changed installed source fixture'


def test_partitioner_bundle_is_separate_closed_and_non_admitting(tmp_path,monkeypatch):
    root,identity=fixture(tmp_path);out=tmp_path/'partitioner';row=S.freeze(out,identity,'partitioner')
    assert P.validate_bundle(out,identity)==row
    assert row['schema']=='relational_compiled_sporc_partitioner_diagnostic_v1'
    assert row['declaration']['partitioner']['installed_source_sha256']==H.POLICY['installed_source_sha256']
    assert set(row['sources_sha256'])==set(P.FILES)|{'worker.sh','part_ev_relational_partitioner_fix.py'}
    assert '--job-name=evrel_partition_diag' in row['request'] and '--time=30' in row['request']
    assert row['declaration']['diagnostic_bytes']==2**30 and row['declaration']['compiler_cache_bytes']==512*2**20
    assert row['authorizes_training'] is row['production_submission'] is False
    with (out/'part_ev_relational_partitioner_fix.py').open('a') as f:f.write('\n# changed\n')
    monkeypatch.setattr(S.subprocess,'check_output',lambda *a,**k:pytest.fail('Changed guard reached Slurm'))
    with pytest.raises(ValueError,match='source changed'):S.submit(out,identity,{},'partitioner')
    assert not (out/'submission.json').exists() and not (root/'benchmark.json').exists()


def test_partitioner_plan_remains_stdlib_read_only(tmp_path,monkeypatch,capsys):
    root,_=fixture(tmp_path);repo=tmp_path/'repo';repo.mkdir();monkeypatch.setattr(S,'ROOT',repo)
    out=repo/'diagnostics/partitioner'
    assert S.main(['--stage','partitioner','--campaign',str(root),'--output',str(out)])==0
    assert 'evrel_partition_diag' in capsys.readouterr().out and not out.exists()


def test_changed_first_backend_graph_cannot_reach_compiler(tmp_path):
    from tests.test_part_ev_relational_compiler_diagnostic import fake_session,fake_graph
    session=fake_session(tmp_path);original=session.execution.audited_backend
    with P.Trace(tmp_path,0,'local',{},watchdog=False,decl=P.declaration('partitioner')) as trace:
        with P.observe_backend(trace,session):
            with pytest.raises(ValueError,match='First backend graph differs'):
                session.execution.audited_backend(fake_graph(),[])
    assert not session.execution.graphs and session.execution.audited_backend is original


def test_reconstruction_preserves_defaults_annotations_and_does_not_reevaluate_them():
    calls=[]
    def marker():calls.append(1);return object()
    source=helper_source().replace('max_range):',
        'max_range, option: marker()=marker(), *, kw: marker()=marker()) -> marker():',1)
    scope=dict(__name__='labelled_CPU_fixture',heapq=heapq,List=List,Tuple=Tuple,
        fx=SimpleNamespace(Node=Node),marker=marker)
    exec(compile(source,'<defaults_fixture>','exec'),scope)
    original=scope['solve_min_cut'];annotations=original.__annotations__.copy();count=len(calls)
    fixed,_=H.replacement(original,source)
    assert len(calls)==count
    assert fixed.__defaults__ is original.__defaults__ and fixed.__kwdefaults__ is original.__kwdefaults__
    assert fixed.__annotations__==annotations


def test_prepared_environment_can_be_reauthenticated_inside_active_scope(tmp_path,monkeypatch):
    # A labelled installed-module fixture exercises the real identity/code path
    # without pretending local Torch/CPU is the frozen 2.5.1/CUDA runtime.
    import torch
    import torch._functorch as functorch
    from types import ModuleType
    module=ModuleType('torch._functorch.partitioners')
    path=tmp_path/'torch/_functorch/partitioners.py';path.parent.mkdir(parents=True)
    source=helper_source();path.write_text(source,encoding='utf-8');module.__file__=str(path)
    module.__dict__.update(heapq=heapq,List=List,Tuple=Tuple,fx=SimpleNamespace(Node=Node))
    exec(compile(source,str(path),'exec'),module.__dict__)
    monkeypatch.setattr(functorch,'partitioners',module,raising=False)
    monkeypatch.setattr(H.sys,'prefix',str(tmp_path))
    monkeypatch.setattr(H.importlib.metadata,'version',lambda name:'CPU fixture')
    for k,v in dict(python='.'.join(map(str,sys.version_info[:3])),torch=torch.__version__,
            triton='CPU fixture',installed_source_sha256=H.sha(path.read_bytes())).items():
        monkeypatch.setitem(H.CORE_POLICY,k,v)
    original=module.solve_min_cut;before=H.attest()
    with H.overlay() as proof:
        fixed=module.solve_min_cut
        after=H.attest()
        assert module.solve_min_cut is fixed and fixed is not original
        assert after['original_function_ast_sha256']==before['original_function_ast_sha256']
        assert after['fixed_function_ast_sha256']==before['fixed_function_ast_sha256']
        with pytest.raises(ValueError,match='Nested partitioner'):
            with H.overlay():pytest.fail('Nested overlay entered')
    assert module.solve_min_cut is original and proof['restored'] and H._ACTIVE is None
