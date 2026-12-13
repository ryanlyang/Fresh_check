"""Factories bind only this execution namespace; Tigris module globals are untouched."""
from functools import cached_property
from importlib import import_module
from types import SimpleNamespace
from . import config as C

class Context:
    def __init__(self):
        self.config=SimpleNamespace(**{n:getattr(C,n) for n in ('SCHEMA','SCIENCE','TASK','COUNTS','POLICY','PARITY','recipe','science_hash','budget')},
            RESOURCES=C.PLATFORM,method='particle_field',source_package='part_ev_particle_field',title='Particle-field neural operator replacement')
    def source(self,name):return import_module('part_ev_particle_field.'+name)
    @cached_property
    def model(self):
        from . import model as M
        return SimpleNamespace(build_model=M.build_model,inventory=M.inventory,deployment=M.deployment,
            head_key=lambda n:True,assert_clear=lambda m:None,close=lambda m:None)
    @cached_property
    def protocol(self):return import_module(__package__+'.protocol')
    @cached_property
    def runtime(self):return import_module(__package__+'.runtime').create(self)
    @cached_property
    def restart(self):return import_module(__package__+'.restart').create(self)
    @cached_property
    def engine(self):return import_module(__package__+'.engine').create(self)
    @cached_property
    def verification(self):return import_module(__package__+'.verification')
    @cached_property
    def benchmark(self):return import_module(__package__+'.benchmark').create(self)
    @cached_property
    def precision(self):return import_module(__package__+'.precision')
    @cached_property
    def observations(self):return self.source('observations')
    @cached_property
    def scopes(self):
        import torch
        return SimpleNamespace(scope=torch.profiler.record_function)

_CONTEXT=None
def context():
    global _CONTEXT
    if _CONTEXT is None:_CONTEXT=Context()
    return _CONTEXT
