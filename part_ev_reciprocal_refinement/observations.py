"""Scoped detached health publication; no mutation inside checkpointed stages."""
from contextlib import contextmanager
from contextvars import ContextVar
ACTIVE=ContextVar('refinement_health',default=None)

@contextmanager
def collect(enabled=True,identity=0):
    value={'logical_forward':identity} if enabled else None;token=ACTIVE.set(value)
    try:yield value
    finally:ACTIVE.reset(token)
