"""Retain every native parameter and equation; select fixed checkpoint regions."""
from types import SimpleNamespace
import torch
from torch import nn
from part_ev_measurement_axial.block import AxialStage
from . import policy as K

class TilePolicyStage(AxialStage):
    def __init__(self,original,enabled):
        nn.Module.__init__(self)
        if original._parameters or original._buffers:raise ValueError('Review new direct stage state')
        for name,child in original.named_children():self.add_module(name,child)
        self.training=original.training;self.tile_checkpointed=enabled
    def forward(self,h,z,bias,valid,*,checkpointed=True,masks=None,messages=True):
        return super().forward(h,z,bias,valid,checkpointed=self.tile_checkpointed,masks=masks,messages=messages)

def configure(model,mode):
    if mode not in (*K.MODES,K.REFERENCE):raise ValueError('Undeclared checkpoint schedule')
    if any(isinstance(s,TilePolicyStage) for s in model.stages):raise ValueError('Configure fresh model only')
    before=[(n,id(p)) for n,p in model.named_parameters()]
    if mode!=K.REFERENCE:
        model.stages=nn.ModuleList(TilePolicyStage(s,enabled) for s,enabled in zip(model.stages,K.MODES[mode]))
        model.checkpointed=False
    if before!=[(n,id(p)) for n,p in model.named_parameters()]:raise ValueError('Parameter identity/order changed')
    if len(before)!=595 or sum(p.numel() for p in model.parameters())!=2539618 or model.query_chunk!=32 or len(model.stages)!=8 or len(model.cls_blocks)!=2:
        raise ValueError('Axial architecture changed')
    return model

def api(original,mode):
    def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
        if architecture!='candidate' or seed!=101:raise ValueError('Fresh seed-101 candidate only')
        model=original.build_model(architecture,seed=seed,trim=trim,checkpointed=checkpointed)
        return configure(model,mode) if checkpointed else model
    return SimpleNamespace(build_model=build_model,close=original.close,inventory=original.inventory,deployment=original.deployment)
