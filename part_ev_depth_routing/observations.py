"""Detached opt-in summaries, bounded by the six sites and three groups."""
from contextvars import ContextVar
from contextlib import contextmanager
import torch
SUMMARY = ContextVar('depth_routing_summary',default=None)
INTERVENTION = ContextVar('depth_routing_intervention',default=None)
SOURCE_MEANS = ContextVar('depth_routing_source_means',default=None)

@contextmanager
def collect(enabled=True):
    result={};token=SUMMARY.set(result if enabled else None)
    source_token=SOURCE_MEANS.set({} if enabled else None)
    try:yield result
    finally:SUMMARY.reset(token);SOURCE_MEANS.reset(source_token)

@contextmanager
def intervene(mode):
    token=INTERVENTION.set(mode)
    try:yield
    finally:INTERVENTION.reset(token)

def source(group,delta,valid):
    row=SUMMARY.get()
    if row is None:return
    with torch.no_grad():
        x=delta.detach()[valid].float()
        means=SOURCE_MEANS.get();vector=x.mean(0)
        cosines={str(g):float(torch.nn.functional.cosine_similarity(vector[None],v[None],dim=-1))
            for g,v in means.items()}
        means[group]=vector
        row['group_'+str(group)]=dict(rms=float(x.square().mean().sqrt()),
            mean_direction_cosines_to_earlier=cosines)

def consumer(site,current,routed,correction,probabilities,valid):
    row=SUMMARY.get()
    if row is None:return
    with torch.no_grad():
        p=probabilities.detach()[valid].float()
        c=correction.detach()[valid].float();h=current.detach()[valid].float()
        effective=(routed.detach()[valid].float()-h)
        row['site_'+str(site)]=dict(probabilities=p.mean(0).cpu().tolist(),
            particle_jet_probability_variance=p.var(0,unbiased=False).cpu().tolist(),
            entropy=(-(p*p.clamp_min(1e-30).log()).sum(-1)).mean(0).cpu().tolist(),
            correction_rms=float(c.square().mean().sqrt()),native_rms=float(h.square().mean().sqrt()),
            rounded_to_zero_fraction=float(((c!=0)&(effective==0)).float().mean()))
