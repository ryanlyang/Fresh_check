"""Opt-in bounded profiling, with no production activation/state retention."""
from contextvars import ContextVar
from contextlib import nullcontext
import torch
ENABLED=ContextVar('decay_profile',default=False)
def scope(name):
    return torch.profiler.record_function('decay.'+name) if ENABLED.get() else nullcontext()


