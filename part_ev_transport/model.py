"""Native all-eight State-EV, replacing only four attention weight operators."""
import hashlib
import torch
from part_ev_fullscale.model import reference_metadata
from .native import build_native
from .budget import SenderBudget
from .attention import TransportAttention
from .config import COUNTS,SCIENCE,CLASSES
from .native_attention import source_identity

def check_inputs(model,inputs):
    if len(inputs)!=4:raise ValueError('Complete four-input dense jet required')
    mask=inputs[3]
    if (mask.ndim!=3 or mask.shape[1]!=1 or mask.shape[0]<1 or not 1<=mask.shape[2]<=128
            or not bool(torch.isfinite(mask).all()&((mask==0)|(mask==1)).all()&mask.bool().any(-1).all())):
        raise ValueError('Every jet requires a finite binary mask and 1..128 valid particles')

def build_model(architecture='transport',*,seed=101,trim=True,use_amp=False,checkpointed=True,chunk=2):
    if architecture not in COUNTS or chunk not in (1,2,8):raise ValueError('Unsupported transport arm/head chunk')
    reference_metadata();source_identity()
    model=build_native(seed=seed,trim=trim,use_amp=use_amp)
    if architecture=='transport':
        isolated=int.from_bytes(hashlib.sha256(f'{seed}:relaxed-transport-v1'.encode()).digest()[:8],'little')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(isolated&((1<<63)-1))
            for i in SCIENCE['blocks']:
                attn=model.mod.blocks[i].attn.attention
                if attn.state is None or attn.routing is not None or attn.variance is not None:
                    raise ValueError('Wrong native State-EV architecture')
                attn.transport=SenderBudget();attn.transport_index=i
                attn.transport_checkpointed=checkpointed;attn.transport_chunk=chunk
                attn.__class__=TransportAttention
    model.register_forward_pre_hook(check_inputs)
    model.study_architecture=architecture
    if sum(p.numel() for p in model.parameters())!=COUNTS[architecture]:raise ValueError('Parameter contract changed')
    inventory(model)
    return model

def inventory(model):
    result={n:dict(shape=list(p.shape),parameters=p.numel()) for n,p in model.named_parameters()}
    if len(list(model.named_parameters(remove_duplicate=False)))!=len(result):raise ValueError('Parameter aliases forbidden')
    return result

def head_key(name):return '.transport.' in name

def deployment(arm):
    if arm not in COUNTS:raise ValueError('Unknown deployment arm')
    return dict(schema='transport_deployment_v1',architecture=arm,parameters=COUNTS[arm],
        native='full_noncompact_state_layerwise_width32_query64',classes=CLASSES,
        transport=SCIENCE if arm=='transport' else None,
        inputs=[dict(name=n,channels=c) for n,c in [('pf_points',2),('pf_features',17),('pf_vectors',4),('pf_mask',1)]],
        particle_limit=128,precision='fp32',whole_model=True)
