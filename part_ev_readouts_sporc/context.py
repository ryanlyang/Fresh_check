"""Per-campaign factories; never mutate a Tigris package's module globals."""
from functools import cached_property
from importlib import import_module
from .config import configuration


class Context:
    def __init__(self,method):self.config=configuration(method);self.backend=None
    def source(self,name):return import_module(self.config.source_package+'.'+name)
    @cached_property
    def native_evidence(self):
        return import_module('.native_'+self.config.method, __package__)
    @cached_property
    def model(self):
        from .model import Adapter
        return Adapter(self)
    @cached_property
    def runtime(self):
        from .runtime import create
        return create(self)
    @cached_property
    def protocol(self):
        from .protocol import create
        return create(self)
    @cached_property
    def restart(self):
        from .restart import create
        return create(self)
    @cached_property
    def engine(self):
        from .engine import create
        return create(self)
    @cached_property
    def verification(self):
        from .verification import create
        return create(self)
    @cached_property
    def benchmark(self):
        from .benchmark import create
        return create(self)
    @cached_property
    def evidence(self):
        from .evidence import create
        return create(self)
    @cached_property
    def submission(self):
        from .submission import create
        return create(self)
    @cached_property
    def status(self):
        from types import SimpleNamespace
        from .status import display,allocated_cost
        return SimpleNamespace(display=lambda output:display(self,output),allocated_cost=allocated_cost)
    @cached_property
    def precision(self):return self.source('precision')
    @cached_property
    def observations(self):return self.source('observations')
    @cached_property
    def scopes(self):
        import torch
        from types import SimpleNamespace
        return SimpleNamespace(scope=torch.profiler.record_function)
