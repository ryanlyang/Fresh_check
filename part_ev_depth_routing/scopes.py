"""Opt-in bounded profiling; no hooks or mutable live tensor cache."""
from contextvars import ContextVar
from contextlib import nullcontext
import torch
ENABLED = ContextVar('depth_routing_profile',default=False)

def scope(name):
    return torch.profiler.record_function('routing.'+name) if ENABLED.get() else nullcontext()
