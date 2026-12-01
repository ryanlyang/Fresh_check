"""Opt-in bounded detached head summaries; no persistent/live graph cache."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

CURRENT=ContextVar('multimode_observations',default=None)
LABELS=ContextVar('multimode_diagnostic_labels',default=None)
INTERVENTION=ContextVar('multimode_intervention',default=None)

@contextmanager
def collect(enabled=True,*,labels=None):
    result={};token=CURRENT.set(result if enabled else None);target=LABELS.set(labels)
    try:yield result
    finally:CURRENT.reset(token);LABELS.reset(target)

@contextmanager
def intervene(mode):
    if mode not in ('collapse_first','mean_direction','half_scale'):raise ValueError('Unknown intervention')
    token=INTERVENTION.set(mode)
    try:yield
    finally:INTERVENTION.reset(token)

def record(scores,prototypes,raw_scale,scale,bias,guard,log_radius):
    row=CURRENT.get()
    if row is None:return
    with torch.no_grad():
        r=scores.detach().softmax(-1);mean=r.mean(0)
        entropy=lambda p:-(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)
        h=entropy(mean);conditional=entropy(r).mean(0)
        row.update(scale=float(scale),raw_scale=float(raw_scale.detach()),class_bias=bias.detach().cpu().tolist(),
            mean_responsibility=mean.cpu().tolist(),entropy_mean=h.cpu().tolist(),
            mean_entropy=conditional.cpu().tolist(),specialization=(h-conditional).cpu().tolist(),
            effective_modes=h.exp().cpu().tolist(),prototype_cosines=torch.einsum('ckd,cjd->ckj',
                prototypes.detach(),prototypes.detach()).cpu().tolist(),
            prototype_log_radii=log_radius.detach().cpu().tolist(),feature_guard_count=int(guard.sum()),
            events=scores.shape[0],label_conditioning=False)
        labels=LABELS.get()
        if labels is not None:
            # Targets affect detached diagnostics ONLY, never the score/gradient.
            chosen=r[torch.arange(len(r),device=r.device),labels]
            counts=torch.bincount(labels,minlength=10)
            sums=torch.zeros(10,r.shape[-1],device=r.device,dtype=torch.float64)
            sums.index_add_(0,labels,chosen.double())
            entropies=torch.zeros(10,device=r.device,dtype=torch.float64)
            entropies.index_add_(0,labels,entropy(chosen).double())
            row['true_class_statistics']=dict(counts=counts.cpu().tolist(),
                responsibility_sum=sums.cpu().tolist(),entropy_sum=entropies.cpu().tolist())
