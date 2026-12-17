"""Mechanism/capacity definitions only. Never automatic full-training tasks."""
import torch
from torch import nn
from .model import build_model

def mixed_grouping(**kwargs):return build_model('mixed',**kwargs)
def identity_exchange(**kwargs):return build_model('identity',**kwargs)

def parameter_capacity(*,seed=101,trim=True):
    model=build_model('control',seed=seed,trim=trim)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for block in model.mod.blocks:
            block.ffn_dim=614
            block.fc1=nn.Linear(128,614);block.post_fc_norm=nn.LayerNorm(614,eps=1e-5);block.fc2=nn.Linear(614,128)
    if sum(p.numel() for p in model.parameters())!=2538806:raise ValueError('Declared width614 capacity control changed')
    return model
