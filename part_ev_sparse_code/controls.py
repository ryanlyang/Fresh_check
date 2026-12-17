"""Mechanism controls only; no automatic additional full trainings."""
import torch
from torch import nn
from .model import build_model
def diagonal(**kw):return build_model('diagonal',**kw)
def one_step(**kw):return build_model('one_step',**kw)
def ffn_compute(*,seed=101,trim=True):
    model=build_model('control',seed=seed,trim=trim)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for b in model.mod.blocks:
            b.ffn_dim=1024;b.fc1=nn.Linear(128,1024);b.post_fc_norm=nn.LayerNorm(1024);b.fc2=nn.Linear(1024,128)
    if sum(p.numel() for p in model.parameters())!=3388326:raise ValueError('Width1024 compute control')
    return model
