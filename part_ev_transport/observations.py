"""Opt-in detached bounded summaries; never retain a computation graph."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

CURRENT=ContextVar('transport_diagnostics',default=None)
# Verification-only switches live in a scoped context, never in checkpoint/model state.
NATIVE=ContextVar('transport_native_verification',default=False)
DENSE=ContextVar('transport_dense_verification',default=False)

@contextmanager
def collect(enabled=True):
    row={};token=CURRENT.set(row if enabled else None)
    try:yield row
    finally:CURRENT.reset(token)

def record(index,p0,t,mix,c,gate,valid):
    row=CURRENT.get()
    if row is None:return
    with torch.no_grad():
        v=valid[:,None,:,None];key=valid[:,None,None,:]
        mass=t.sum(-2);n=valid.sum(-1)[:,None,None]
        # x log x = 0 at x=0, including underflowed probabilities.
        entropy=-(torch.special.xlogy(t,t).masked_fill(~(v&key),0).sum(-1))
        kl=torch.special.xlogy(mass,mass/c.clamp_min(torch.finfo(c.dtype).tiny))-mass+c
        native_mass=p0.float().masked_fill(~v,0).sum(-2)
        mixed_mass=mix.float().masked_fill(~v,0).sum(-2)
        ratio=mass/c.clamp_min(torch.finfo(c.dtype).tiny)
        valid_columns=key.squeeze(-2).expand_as(c)
        row[str(index)]=dict(gates=gate.detach().sigmoid().cpu().tolist(),
            row_error=float((t.sum(-1)-1).masked_fill(~v.squeeze(-1),0).abs().max()),
            native_row_error=float((p0.float().sum(-1)-1).abs().max()),
            mixed_row_error=float((mix.float().sum(-1)-1).abs().max()),
            entropy=float(entropy.sum()/(valid.sum()*t.shape[1])),
            budget_min=float(c.masked_fill(~key.squeeze(-2),float('inf')).min()),
            budget_sum_error=float((c.sum(-1)-n.squeeze(-1)).abs().max()),
            column_kl=float(kl.masked_fill(~key.squeeze(-2),0).sum()/valid.sum()),
            native_incoming_max=float(native_mass.max()),transport_incoming_max=float(mass.max()),
            mixed_incoming_max=float(mixed_mass.max()),mass_to_budget_max=float(ratio.masked_fill(~valid_columns,0).max()),
            fraction_exceeding_budget=float((mass>c).masked_select(valid_columns).float().mean()),
            fraction_near_floor=float((c<.055).masked_select(valid_columns).float().mean()),
            transport_concentration=float(t.square().sum(-1).masked_select(v.squeeze(-1).expand_as(t.sum(-1))).mean()),
            perturbation_rms=float((mix.float()-p0.float()).square().mean().sqrt()))
