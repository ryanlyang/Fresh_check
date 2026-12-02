"""Explicit per-method contexts, never rebinding another study's module globals."""
from functools import cached_property
from importlib import import_module
from .config import configuration


class Context:
    def __init__(self,method):self.config=configuration(method)

    @cached_property
    def model(self):
        from .model import Adapter
        return Adapter(self.config)

    @cached_property
    def protocol(self):
        from .protocol import create
        return create(self)

    @cached_property
    def submission(self):
        from .submission import create
        return create(self)

    @cached_property
    def runtime(self):
        from .runtime import create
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
    def diagnostics(self):
        from .diagnostics import create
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
    def status(self):
        from .status import create
        return create(self)

    @cached_property
    def precision(self):return import_module(self.config.source_package+'.precision')

    @cached_property
    def local_verification(self):return import_module(self.config.source_package+'.verification')

    @cached_property
    def source_diagnostics(self):return import_module(self.config.source_package+'.diagnostics')

    @cached_property
    def scopes(self):return import_module(self.config.source_package+'.scopes')

    @cached_property
    def observations(self):return import_module(self.config.source_package+'.observations')
