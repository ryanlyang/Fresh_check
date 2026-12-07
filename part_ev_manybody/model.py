"""Native backbone unchanged; candidate-owned fused state heads in blocks 7/8."""
import hashlib
import torch
from torch import nn
from part_ev_fullscale.model import reference_metadata
from part_ev_state_compare.model import build_model as reference_model
from part_ev_state_speed.model import FastStateMessage
from .config import SCIENCE,COUNTS,CLASSES
from .messages import ManyBodyHead,ManyBodyStateMessage

def head_key(name):return '.many_body.' in name

def inventory(model):
    entries=list(model.named_parameters(remove_duplicate=False))
    if len({id(v) for _,v in entries})!=len(entries):raise ValueError('Parameter aliases forbidden')
    return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in entries]

def check_inputs(_model,values):
    if len(values)!=4:raise ValueError('Four standard inputs required')
    mask=values[3]
    if (mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[2]<=128 or mask.shape[0]<1
            or not bool(mask.bool().any(-1).all())
            or any(x.shape!=(mask.shape[0],c,mask.shape[2]) for x,c in zip(values,(2,17,4,1)))):
        raise ValueError('Aligned nonempty native jets with 1..128 particles required')

def build_model(arm='manybody',*,seed=101,trim=True,use_amp=False,checkpointed=True,tile=16,control_tile=64):
    if arm not in COUNTS or tile not in (16,64) or control_tile not in (16,64):raise ValueError('Unknown model/probe tiling')
    reference_metadata();model=reference_model('state_layerwise',seed=seed,trim=trim,use_amp=use_amp)
    for index in (6,7):
        state=model.mod.blocks[index].attn.attention.state
        if type(state) is not FastStateMessage or tuple(state.output.shape)!=(8,16,32):
            raise ValueError('Audited full rank-32 State-EV structure required')
        if arm=='manybody':
            state.__class__=ManyBodyStateMessage
            label=f'block{index+1}'
            stage_seed=int.from_bytes(hashlib.sha256(f'{seed}:factorized-many-particle-v1:{label}'.encode()).digest()[:8],'little')&((1<<63)-1)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(stage_seed)
                state.many_body=ManyBodyHead(label)
            state.chunk_size=tile;state.checkpointed=checkpointed
        else:state.chunk_size=control_tile
    # Keep model.architecture for the existing wrapper's finally cleanup.
    model.study_architecture=arm;model.register_forward_pre_hook(check_inputs)
    if sum(p.numel() for p in model.parameters())!=COUNTS[arm]:raise ValueError('Many-body capacity contract changed')
    inventory(model);return model

def deployment():
    return dict(schema='factorized_manybody_deployment_v1',architecture='manybody',science=SCIENCE,
        parameters=COUNTS['manybody'],classes=CLASSES,whole_model=True,precision='fp32',particle_limit=128,
        inputs=[dict(name=n,channels=c) for n,c in [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]])
