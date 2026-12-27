"""Process-local backport of PyTorch's duplicate-heap guard.

Algorithm attribution: PyTorch PR #145082, BSD-3-Clause licensed PyTorch.
https://github.com/pytorch/pytorch/pull/145082
Only find_first_unfusible's successor insertion changes. Neither the min-cut
heuristic nor its returned cut, solver tensor program or compiler flags change.
No installed file is written. Callers freeze their scope and admission policy;
this helper never independently authorizes training. The diagnostic copy that
passed on both A100 ranks in job 22265951 remains immutable in its own output.
"""
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib.metadata
import marshal
from pathlib import Path
import sys
import __future__

POLICY=dict(version='relational_partitioner_duplicate_heap_guard_diagnostic_v1',
    upstream='https://github.com/pytorch/pytorch/pull/145082',
    python='3.10.21',torch='2.5.1+cu118',triton='3.1.0',
    installed_source_sha256='f95aefc0d4a229508fca0c70b9c27217112ed952f36b43a19c73cf877086da52',
    function='solve_min_cut.find_first_unfusible',
    change='insert_successor_tuple_only_if_absent_from_pending_heap',
    tuple_identity='forward_order_node_and_fusibility_boolean',
    scope='compiler_and_profile_inside_this_diagnostic_worker_only',
    installed_files='read_only',fallback=False,authorizes_training=False,
    production_submission=False,
    first_backend_graph=dict(nodes=123,
        code_sha256='e56a519b5f946b9d4a9617366dae65305a3eeed8a7a8b32e0981d21a5a7cf411'))

CORE_POLICY={k:v for k,v in POLICY.items() if k not in ('first_backend_graph','scope')}
CORE_POLICY.update(version='torch251_min_cut_duplicate_heap_guard_v1',scope='caller_owned_worker_lifetime')
_ACTIVE=None

# The user's installed helper, structurally checked before changing one call.
# Whitespace/line-number differences do not authorize a different algorithm.
ORIGINAL='''def find_first_unfusible(start_nodes: List[fx.Node], max_range: int) -> int:
    """
    Finds the first unfusible node in the chain of nodes starting from
    `start_nodes` and returns its position.
    """
    sorted_nodes: List[Tuple[int, fx.Node, bool]] = []
    for n in start_nodes:
        heapq.heappush(sorted_nodes, (node_info.get_fw_order(n), n, True))
    while len(sorted_nodes) > 0:
        _, node, node_is_fusible = heapq.heappop(sorted_nodes)
        if not node_is_fusible:
            return node_info.get_fw_order(node)
        for user in node.users:
            if node_info.is_required_fw(user):
                if node_info.get_fw_order(user) > max_range:
                    continue
                heapq.heappush(
                    sorted_nodes,
                    (node_info.get_fw_order(user), user, is_fusible(node, user)),
                )
    return max_range
'''


def require(value,message):
    if not value:raise ValueError(message)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def structure(node):
    import inspect
    node=copy.deepcopy(node)
    for fn in ast.walk(node):
        if isinstance(fn,ast.FunctionDef) and ast.get_docstring(fn,clean=False) is not None:
            fn.body[0].value.value=inspect.cleandoc(fn.body[0].value.value)
    return ast.dump(node,include_attributes=False)


def rewrite(source):
    """Pure AST transformation, also used by exhaustive local graph tests."""
    tree=ast.parse(source)
    parents=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='solve_min_cut']
    require(len(parents)==1,'Expected one top-level solve_min_cut')
    parent=parents[0]
    require(not parent.decorator_list,'Unexpected partitioner decorators')
    helpers=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='find_first_unfusible']
    require(len(helpers)==1 and helpers[0] in parent.body,'Unexpected partitioner helper placement')
    helper=helpers[0];expected=ast.parse(ORIGINAL).body[0]
    require(structure(helper)==structure(expected),'Installed duplicate-heap helper does not match the reviewed original')
    original=copy.deepcopy(parent)
    calls=[n for n in ast.walk(helper) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and structure(n.value)==structure(ast.parse('heapq.heappush(sorted_nodes, '
            '(node_info.get_fw_order(user), user, is_fusible(node, user)))',mode='eval').body)]
    require(len(calls)==1,'Expected exactly one successor insertion')
    target=calls[0]
    containers=[n for n in ast.walk(helper) if isinstance(n,ast.If) and target in n.body]
    require(len(containers)==1,'Unexpected insertion context')
    body=containers[0].body;index=body.index(target)
    replacement=ast.parse('val = (node_info.get_fw_order(user), user, is_fusible(node, user))\n'
        'if val not in sorted_nodes:\n    heapq.heappush(sorted_nodes, val)').body
    for node in replacement:
        for child in ast.walk(node):
            if isinstance(child,(ast.stmt,ast.expr)):
                ast.copy_location(child,target)
    body[index:index+1]=replacement
    # Prove the remainder of solve_min_cut's AST is identical by reversing the
    # replacement in a copy. This does not replace any min-cut policy or flag.
    reverse=copy.deepcopy(parent)
    reverse_helper=next(n for n in reverse.body if isinstance(n,ast.FunctionDef) and n.name=='find_first_unfusible')
    reverse.body[reverse.body.index(reverse_helper)]=copy.deepcopy(expected)
    require(structure(reverse)==structure(original),'Non-helper partitioner computation changed')
    return original,parent


def function_code(node,original):
    """Compile only a function definition, without evaluating its annotations/defaults."""
    node=copy.deepcopy(node);node.returns=None
    for arg in (*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs):arg.annotation=None
    for arg in (node.args.vararg,node.args.kwarg):
        if arg is not None:arg.annotation=None
    node.args.defaults=[];node.args.kw_defaults=[None]*len(node.args.kwonlyargs)
    flags=original.__code__.co_flags & __future__.annotations.compiler_flag
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
    scope={}
    exec(compile(module,original.__code__.co_filename,'exec',flags=flags,dont_inherit=True),original.__globals__,scope)
    result=scope[original.__name__]
    result.__defaults__=original.__defaults__;result.__kwdefaults__=original.__kwdefaults__
    result.__annotations__=original.__annotations__.copy()
    result.__module__=original.__module__;result.__qualname__=original.__qualname__
    return result


def code_structure(code):
    """Ignore source locations; retain all executable code and nested functions."""
    from types import CodeType
    return (code.co_code,tuple(code_structure(v) if isinstance(v,CodeType) else v for v in code.co_consts),
        code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,code.co_flags,
        code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount)


def replacement(original,source):
    require(not original.__code__.co_freevars,'Unexpected closed-over partitioner')
    before,after=rewrite(source)
    require(original.__code__.co_firstlineno==before.lineno,'Installed partitioner function location changed')
    unmodified=function_code(before,original)
    require(code_structure(unmodified.__code__)==code_structure(original.__code__),
        'Loaded partitioner code differs from its authenticated source')
    fixed=function_code(after,original)
    require(code_structure(fixed.__code__)!=code_structure(original.__code__),'Duplicate guard was not applied')
    return fixed,dict(original_function_ast_sha256=sha(structure(before).encode()),
        fixed_function_ast_sha256=sha(structure(after).encode()),
        original_code_sha256=sha(marshal.dumps(original.__code__)),
        fixed_code_sha256=sha(marshal.dumps(fixed.__code__)))


def installed():
    """Fail closed on every unreviewed installed-runtime/source identity."""
    import torch
    from torch._functorch import partitioners
    require('.'.join(map(str,sys.version_info[:3]))==CORE_POLICY['python'],'Unreviewed partitioner Python runtime')
    require(torch.__version__==CORE_POLICY['torch'] and importlib.metadata.version('triton')==CORE_POLICY['triton'],
        'Unreviewed partitioner Torch/Triton runtime')
    path=Path(partitioners.__file__).resolve(strict=True)
    require(path.is_relative_to(Path(sys.prefix).resolve()) and path.as_posix().endswith('/torch/_functorch/partitioners.py'),
        'Unexpected installed partitioner path')
    raw=path.read_bytes()
    require(sha(raw)==CORE_POLICY['installed_source_sha256'],'Installed partitioner source hash changed')
    if _ACTIVE is None:original=partitioners.solve_min_cut
    else:
        module,original,active=_ACTIVE
        require(module is partitioners and partitioners.solve_min_cut is active,
            'Active partitioner guard changed during environment attestation')
    require(original.__globals__ is partitioners.__dict__ and original.__module__==partitioners.__name__
        and Path(original.__code__.co_filename).resolve()==path,'Unexpected loaded partitioner function')
    fixed,proof=replacement(original,raw.decode())
    if _ACTIVE is not None:
        require(code_structure(active.__code__)==code_structure(fixed.__code__),
            'Active partitioner code differs from the authenticated guard')
    return partitioners,path,original,fixed,dict(policy=dict(CORE_POLICY),path=str(path),**proof)


def attest():
    """CPU metadata/code preflight only; no patch, tensor, GPU or file write."""
    return installed()[-1]


@contextmanager
def overlay():
    global _ACTIVE
    require(_ACTIVE is None,'Nested partitioner overlay forbidden')
    module,path,original,fixed,proof=installed()
    proof.update(installed_source_unchanged=True,restored=False)
    module.solve_min_cut=fixed;_ACTIVE=(module,original,fixed)
    try:yield proof
    finally:
        intact=module.solve_min_cut is fixed
        module.solve_min_cut=original;_ACTIVE=None
        proof['restored']=module.solve_min_cut is original
        proof['installed_source_unchanged']=sha(path.read_bytes())==CORE_POLICY['installed_source_sha256']
        require(intact and proof['restored'] and proof['installed_source_unchanged'],
            'Partitioner overlay or installed source changed during diagnostic')
