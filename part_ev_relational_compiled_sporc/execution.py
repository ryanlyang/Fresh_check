"""Declared compiled solver with explicit exact-eager dispatch-audit calls.

Matching and partitioner functions change only inside each worker's session.
Compilation errors and unexpected compiler bypass are fatal. Scientific state
contains neither compiler objects nor cached code.
"""
from contextlib import contextmanager,nullcontext
from pathlib import Path
import os
import time
from scripts import part_ev_relational_solver_execution as X
from scripts import part_ev_relational_a100_compiler as K
from scripts import part_ev_relational_partitioner_fix as H

POLICY=dict(version='relational_same_node_A100_compiled_partitioner_guard_v2',
    solver=X.PROFILE,host_compiler=K.POLICY,
    audited_calls='original_exact_32_sweeps_while_dispatch_precision_observer_active',
    ordinary_calls='qualified_inductor_backend_execution_required',
    compilation_failure='fatal_no_fallback',cache_bytes=512*2**20,
    compiler_threads=1,
    cache_storage='inside_existing_disposable_budget_with_persistent_reserved_headroom',
    parameter_state='unchanged_no_compiler_objects_in_checkpoints',
    partitioner=H.CORE_POLICY,
    qualification='fresh_full_benchmark_required_diagnostic_22265951_is_supporting_evidence_only')
CURRENT=None


def configure(output,rank,world):
    root=Path(output)/'compiler_cache'/f'world_{world}'/f'rank_{rank}'
    if any(p.is_symlink() for p in (root,*root.parents)):raise ValueError('Compiler cache symlink forbidden')
    os.environ.update(K.environment({}))
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(root/'inductor')
    os.environ['TRITON_CACHE_DIR']=str(root/'triton')
    os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'
    return root


def cache_bytes(output):
    size=0;root=Path(output)/'compiler_cache'
    for path in (root,*root.rglob('*')):
        if path.is_symlink():raise ValueError('Compiler cache symlink forbidden')
        try:
            if path.is_file():size+=path.stat().st_size
        except FileNotFoundError:pass
    if size>POLICY['cache_bytes']:raise OSError('Shared compiler caches exceed the frozen 512-MiB bound')
    return size


class Session:
    def __init__(self,output,*,backend='inductor',cpu_test=False):
        self.output=Path(output);self.execution=X.Execution(backend=backend,cpu_test=cpu_test)
        self.cpu_test=cpu_test;self.partitioner=None;self.guard=None;self.guard_active=False
        self.backend_calls=0;self.compiled_outer_calls=0;self.audited_eager_outer_calls=0;self.compile_seconds=0.
        original_backend=self.execution.audited_backend
        def audited(gm,inputs):
            start=time.monotonic();fn=original_backend(gm,inputs);self.compile_seconds+=time.monotonic()-start
            def counted(*args,**kwargs):
                self.backend_calls+=1
                return fn(*args,**kwargs)
            return counted
        self.execution.audited_backend=audited

    @property
    def phase(self):return self.execution.phase
    @phase.setter
    def phase(self,value):self.execution.phase=value

    def __enter__(self):
        global CURRENT
        from part_ev_relational_template import matching
        if CURRENT is not None:raise ValueError('Nested production execution session forbidden')
        self.original=matching._outer
        self.compiled,self.original_sha256=X.replacement(self.original,self.execution)
        self.execution.outer_source_sha256=self.original_sha256
        def outer(*args,**kwargs):
            from part_ev_relational_template.observations import PRECISION
            if PRECISION.get() is not None:
                self.audited_eager_outer_calls+=1
                return self.original(*args,**kwargs)
            before=self.backend_calls
            result=self.compiled(*args,**kwargs)
            if self.backend_calls-before<4:raise RuntimeError('Ordinary solver call bypassed the compiled backend')
            self.compiled_outer_calls+=1
            return result
        self.guard=nullcontext() if self.cpu_test else H.overlay()
        self.partitioner=self.guard.__enter__();self.guard_active=not self.cpu_test
        self.outer=outer;matching._outer=outer;CURRENT=self
        return self

    @contextmanager
    def eager_reference(self):
        from part_ev_relational_template import matching
        previous=matching._outer;matching._outer=self.original
        try:yield
        finally:matching._outer=previous

    def evidence(self):
        from copy import deepcopy
        guard=None if self.partitioner is None else deepcopy(self.partitioner)
        if guard is not None:
            guard.update(active=self.guard_active,cpu_test=False,
                installed_source_unchanged=H.sha(Path(guard['path']).read_bytes())==H.CORE_POLICY['installed_source_sha256'])
        return dict(policy=POLICY,backend_calls=self.backend_calls,compiled_outer_calls=self.compiled_outer_calls,
            audited_eager_outer_calls=self.audited_eager_outer_calls,compile_seconds=self.compile_seconds,
            cache_bytes=cache_bytes(self.output),compiler=self.execution.evidence(),partitioner=guard)

    def __exit__(self,*exc):
        global CURRENT
        from part_ev_relational_template import matching
        try:
            if matching._outer is not self.outer:raise ValueError('Production solver overlay changed unexpectedly')
        finally:
            matching._outer=self.original;CURRENT=None;self.guard_active=False
            self.guard.__exit__(*exc)


def current():
    if CURRENT is None:raise ValueError('Actual compiled execution session required')
    return CURRENT
