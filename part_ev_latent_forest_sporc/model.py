"""Reuse the exact latent-forest equations and parameter registration."""
from part_ev_latent_forest.model import inventory
from part_ev_latent_forest.model import build_model as original, deployment as original_deployment

def build_model(arm='candidate',*,seed=101,trim=True,checkpointed=True):
    if arm not in ('control','candidate'):raise ValueError('Unknown SPORC forest arm')
    model=original('forest' if arm=='candidate' else arm,seed=seed,trim=trim,checkpointed=checkpointed)
    import torch
    model=torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return model

def deployment():
    return dict(original_deployment(),execution='sporc_two_A100_DDP_global512',
        normalization='SyncBatchNorm_native_both_arms_head_LayerNorm',training_rank_streams=2,cross_platform_resume=False)


def assert_clear(model):
    cache=getattr(model,'_state_pair_cache',None)
    if cache is not None and cache.stem is not None:raise ValueError('Retained State-EV cache survived forward')
