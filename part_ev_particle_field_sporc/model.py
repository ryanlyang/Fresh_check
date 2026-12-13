"""Reuse the exact replacement equations and parameter registration."""
from part_ev_particle_field.model import inventory
from part_ev_particle_field.model import build_model as original, deployment as original_deployment

def build_model(arm='candidate',*,seed=101,trim=True,checkpointed=True):
    model=original(arm,seed=seed,trim=trim,checkpointed=checkpointed)
    if arm=='control':
        import torch
        model=torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    return model

def deployment():
    return dict(original_deployment(),execution='sporc_two_A100_DDP_global512',
        normalization='RMS',training_rank_streams=2,cross_platform_resume=False)
