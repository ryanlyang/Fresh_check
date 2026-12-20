"""Independent per-port factories, without mutating any source model globals."""
from functools import cached_property
from importlib import import_module
from types import SimpleNamespace

class Context:
    def __init__(self,package):
        self.package=package;C=import_module(package+'.config');self.C=C
        self.config=SimpleNamespace(**{n:getattr(C,n) for n in ('SCHEMA','SCIENCE','TASK','COUNTS','POLICY','PARITY','recipe','science_hash','budget')},
            RESOURCES=C.PLATFORM,method=C.METHOD,source_package=C.SOURCE_PACKAGE,title=C.TITLE)
    def source(self,name):return import_module(self.C.SOURCE_PACKAGE+'.'+name)
    def port(self,name):return import_module(self.package+'.'+name)
    @cached_property
    def model(self):return self.port('model')
    @cached_property
    def protocol(self):return self.port('protocol')
    @cached_property
    def runtime(self):return self.port('runtime').create(self)
    @cached_property
    def restart(self):return self.port('restart').create(self)
    @cached_property
    def engine(self):return self.port('engine').create(self)
    @cached_property
    def benchmark(self):return self.port('benchmark').create(self)
    @cached_property
    def verification(self):return self.port('verification')
    @cached_property
    def precision(self):return self.port('precision')
    @cached_property
    def observations(self):return self.source('observations')
    @cached_property
    def scopes(self):
        import torch
        return SimpleNamespace(scope=torch.profiler.record_function)
