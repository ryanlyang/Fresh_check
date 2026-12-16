"""Opt-in diagnostic overlay: the exact 32 sweeps as four compiled eight-sweep blocks.

Never imported by production. The archived module is patched only in memory,
only inside a context encompassing forward/backward, and restored on every exit.
"""
import ast
from contextlib import contextmanager
import hashlib
import inspect
import textwrap
from types import FunctionType

PROFILE=dict(version='relational_sweeps_4x8_inductor_v1',outer_updates=8,sweeps=32,
    block_sweeps=8,blocks=4,fullgraph=True,dynamic=True,cudagraphs=False,
    compiler='inductor',fallback=False,checkpoint_boundaries='unchanged_outer_and_readout',
    cache_families='device_dtype_grad_mode_operand_requires_grad',
    higher_order_admission=False,authorizes_training=False)

# Exact AST expected in the authenticated archive; reject any other finite program.
LOOP='''for _ in range(32):
    u=la-torch.logsumexp(kernel+v[:,:,None,:],-1)
    masked_u=torch.where(valid[:,None,:],u,-torch.inf)
    v=lb-torch.logsumexp(kernel+masked_u[...,None],-2)
    gauge=(b*v).sum(-1,keepdim=True)
    v=v-gauge;u=u+gauge
'''


def block8(kernel,v,la,lb,b,valid):
    import torch
    for _ in range(8):
        u=la-torch.logsumexp(kernel+v[:,:,None,:],-1)
        masked_u=torch.where(valid[:,None,:],u,-torch.inf)
        v=lb-torch.logsumexp(kernel+masked_u[...,None],-2)
        gauge=(b*v).sum(-1,keepdim=True)
        v=v-gauge;u=u+gauge
    return u,v


def validate_block():
    body=ast.parse(textwrap.dedent(inspect.getsource(block8))).body[0].body
    expected=ast.parse(LOOP).body[0];expected.iter=ast.parse('range(8)',mode='eval').body
    if (len(body)!=3 or not isinstance(body[0],ast.Import) or ast.dump(body[1])!=ast.dump(expected)
            or ast.dump(body[2])!=ast.dump(ast.parse('return u,v').body[0])):
        raise ValueError('Compiled block must retain exactly eight original sweeps')


class Execution:
    def __init__(self,*,backend='inductor',cpu_test=False):
        import torch
        from torch._dynamo.backends.registry import lookup_backend
        validate_block()
        if backend not in ('inductor','aot_eager','eager') or (backend!='inductor' and not cpu_test):
            raise ValueError('Only Inductor is allowed in the allocated diagnostic')
        if torch._dynamo.config.suppress_errors:raise ValueError('Compiler error suppression is forbidden')
        self.backend=backend;self.cpu_test=cpu_test;self.graphs=[];self.calls=0;self.phase='qualification';self.outer_source_sha256=None
        self.families={}
        def audited(gm,inputs):
            if self.phase in ('measured','profile'):raise RuntimeError('Compiler invoked inside a timed/profiled window')
            record=dict(code_sha256=hashlib.sha256(gm.code.encode()).hexdigest(),
                phase=self.phase,nodes=len(list(gm.graph.nodes)),dtypes=sorted({str(x.dtype) for x in inputs if isinstance(x,torch.Tensor)}))
            if backend=='inductor':
                result=lookup_backend('inductor')(gm,inputs,config_patches={'triton.cudagraphs':False})
            elif backend=='aot_eager':result=lookup_backend('aot_eager')(gm,inputs)
            else:result=gm.forward
            self.graphs.append(record);return result
        self.audited_backend=audited
        self.compiled=block8 if backend=='eager' else self._call_block

    def _call_block(self,*args):
        import torch
        key=(str(args[0].device),str(args[0].dtype),torch.is_grad_enabled(),tuple(x.requires_grad for x in args))
        if key not in self.families:
            if self.phase in ('measured','profile'):raise RuntimeError('Compiler invoked inside a timed/profiled window')
            # Dynamo caches per code object. Separate independent trial instances
            # and derivative/dtype families without changing global cache limits.
            fn=FunctionType(block8.__code__.replace(),block8.__globals__,'block8')
            self.families[key]=torch.compile(fn,backend=self.audited_backend,fullgraph=True,dynamic=True)
        return self.families[key](*args)

    def sweeps32(self,kernel,v,la,lb,b,valid):
        import torch
        if not self.cpu_test and kernel.device.type!='cuda':raise ValueError('CUDA required; CPU tests must be explicitly labelled')
        if kernel.dtype not in (torch.float32,torch.float64) or any(x.dtype!=kernel.dtype for x in (v,la,lb,b)):
            raise ValueError('Original solver precision must be preserved')
        for _ in range(4):
            u,v=self.compiled(kernel,v,la,lb,b,valid);self.calls+=1
        if u.dtype!=kernel.dtype or v.dtype!=kernel.dtype:raise ValueError('Compiler changed solver output dtype')
        return u,v

    def evidence(self):
        return dict(profile=PROFILE,backend=self.backend,cpu_test=self.cpu_test,
            compiled_blocks=self.calls,graphs=self.graphs,cache_families=[list(k[:3])+[list(k[3])] for k in self.families],
            original_outer_sha256=self.outer_source_sha256,authorizes_training=False)


def replacement(original,execution):
    """Replace precisely the verified loop, preserving the rest of _outer's AST."""
    source=textwrap.dedent(inspect.getsource(original));tree=ast.parse(source)
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!='_outer':
        raise ValueError('Expected archived _outer function')
    expected=ast.dump(ast.parse(LOOP).body[0],include_attributes=False);found=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.With):
            for i,child in enumerate(node.body):
                if isinstance(child,ast.For) and ast.dump(child,include_attributes=False)==expected:found.append((node,i))
    if len(found)!=1:raise ValueError('Archived 32-sweep program changed; refusing overlay')
    node,index=found[0]
    # Preserve original v=zeros_like(b) as well; the helper starts from that v.
    node.body[index]=ast.parse('u,v=__diagnostic_sweeps32(kernel,v,la,lb,b,valid)').body[0]
    scope=original.__globals__.copy();scope['__diagnostic_sweeps32']=execution.sweeps32
    exec(compile(ast.fix_missing_locations(tree),'<relational_solver_diagnostic_overlay>','exec'),scope)
    return scope['_outer'],hashlib.sha256(source.encode()).hexdigest()


@contextmanager
def overlay(matching,execution):
    original=matching._outer
    if getattr(original,'_solver_diagnostic_overlay',False):raise ValueError('Nested solver overlays are forbidden')
    changed,source_sha=replacement(original,execution);changed._solver_diagnostic_overlay=True
    if execution.outer_source_sha256 not in (None,source_sha):raise ValueError('Archived outer function changed between probes')
    execution.outer_source_sha256=source_sha
    matching._outer=changed
    try:yield dict(original_outer_sha256=source_sha,profile=PROFILE)
    finally:matching._outer=original
