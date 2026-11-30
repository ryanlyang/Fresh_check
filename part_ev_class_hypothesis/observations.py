"""Opt-in detached scalar summaries; never an activation cache or model input."""
from contextvars import ContextVar
from contextlib import contextmanager
import torch

SUMMARY=ContextVar('class_hypothesis_summary',default=None)

@contextmanager
def collect(enabled):
    result={};token=SUMMARY.set(result if enabled else None)
    try:yield result
    finally:SUMMARY.reset(token)

def record(native,delta,a,b,mass):
    result=SUMMARY.get()
    if result is None:return
    with torch.no_grad(),torch.autocast(delta.device.type,enabled=False):
        x=delta.detach().float();m=mass.detach().float()
        statistics=torch.stack((x.square().mean().sqrt(),x.abs().max(),
            native.detach().float().square().mean().sqrt(),m.mean(),(m<.001).float().mean(),
            -(a.detach()*a.detach().clamp_min(1e-30).log()).sum(-1).mean(),
            -(b.detach()*b.detach().clamp_min(1e-30).log()).sum(-1).mean()))
        result.update(zip(('correction_rms','correction_max','native_logit_rms','mass_mean',
            'mass_below_zeta','role0_entropy','role1_entropy'),statistics.cpu().tolist()))
