"""Detached opt-in diagnostics; no per-jet state lives on a model instance."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
CURRENT=ContextVar('decay_observation',default=None)
@contextmanager
def collect(enabled=True):
    row={};token=CURRENT.set(row if enabled else None)
    try:yield row
    finally:CURRENT.reset(token)
def record(native,correction,views,g,probability):
    row=CURRENT.get()
    if row is None:return
    with torch.no_grad():
        row.update(correction_rms=float(correction.square().mean().sqrt()),
            correction_max=float(correction.abs().max()),per_class_rms=correction.square().mean(0).sqrt().cpu().tolist(),
            nonnull_mean=probability.mean(0).cpu().tolist(),occupancy_reliability=views.rho.mean(0).cpu().tolist(),
            energy_fraction=(views.momenta[:,:,3]/(views.jet[:,None,3]+1)).mean(0).cpu().tolist(),
            assignment_entropy=float(views.entropy.mean()),negative_m2_count=float(views.statistics[0]),
            conservation_bound_fraction=float(views.statistics[1]))
