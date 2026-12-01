"""Opt-in bounded profiling; no hooks or mutable live tensor cache."""
from contextvars import ContextVar
from contextlib import nullcontext
import torch
ENABLED = ContextVar('modes_profile',default=False)

def scope(name):
    return torch.profiler.record_function('modes.'+name) if ENABLED.get() else nullcontext()
