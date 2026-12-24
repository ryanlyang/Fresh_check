"""Reuse the original equations and parameter objects; decouple checkpoints only."""
from types import SimpleNamespace
import torch
from torch import nn
from part_ev_measurement_axial.block import AxialStage
from .policy import MODES

class TilePolicyStage(AxialStage):
    def __init__(self,original,enabled):
        # No initialization, random draw, parameter copy, alias, or new equation.
        nn.Module.__init__(self)
        if original._parameters or original._buffers:
            raise ValueError('Original stage acquired direct state; review this adapter')
        for name,child in original.named_children():self.add_module(name,child)
        self.training=original.training;self.tile_checkpointed=enabled

    def forward(self,h,z,bias,valid,*,checkpointed=True,masks=None,messages=True):
        return super().forward(h,z,bias,valid,checkpointed=self.tile_checkpointed,
            masks=masks,messages=messages)

def configure(model,mode):
    if mode not in MODES:raise ValueError('Unknown checkpoint program')
    if any(isinstance(s,TilePolicyStage) for s in model.stages):raise ValueError('Configure a fresh model only')
    before=[(n,id(p)) for n,p in model.named_parameters()]
    if mode!='nested':
        outer,inner=MODES[mode]
        model.stages=nn.ModuleList(TilePolicyStage(s,inner) for s in model.stages)
        model.checkpointed=outer
    if before!=[(n,id(p)) for n,p in model.named_parameters()]:raise ValueError('Parameter identity/order changed')
    if (len(list(model.parameters()))!=595 or sum(p.numel() for p in model.parameters())!=2539618
        or model.query_chunk!=32 or len(model.stages)!=8 or len(model.cls_blocks)!=2):
        raise ValueError('Axial architecture changed')
    return model

def api(original,mode):
    def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
        if architecture!='candidate' or seed!=101:raise ValueError('Candidate-only fresh seed-101 diagnostic')
        model=original.build_model(architecture,seed=seed,trim=trim,checkpointed=checkpointed)
        return configure(model,mode) if checkpointed else model
    return SimpleNamespace(build_model=build_model,close=original.close,
        inventory=original.inventory,deployment=original.deployment)
