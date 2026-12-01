"""Complete native construction first; replace only the final affine module."""
import torch
from torch import nn
from .native import build_native
from .head import MultiModeHead
from .config import COUNTS,SCIENCE

def head_key(name):return name.startswith('mod.fc.')

def logits_only(module,args,kwargs):
    if (module.for_inference or not isinstance(module.fc,MultiModeHead)
            or kwargs.get('uu') is not None or kwargs.get('uu_idx') is not None
            or len(args)>3 and args[3] is not None or len(args)>4 and args[4] is not None):
        raise ValueError('Only complete standard-relations ten-class logits are supported')

def build_model(architecture='modes',*,seed=101,trim=True,use_amp=False,checkpointed=True):
    if architecture not in COUNTS:raise ValueError('Unknown multiple-modes arm')
    model=build_native(seed=seed,trim=trim,use_amp=use_amp)
    if architecture=='modes':
        old=model.mod.fc
        if not isinstance(old,nn.Sequential) or len(old)!=1 or type(old[0]) is not nn.Linear:
            raise ValueError('Expected single native affine fc')
        if (old[0].in_features,old[0].out_features,old[0].bias is not None)!=(128,10,True):
            raise ValueError('Native classifier shape changed')
        model.mod.fc=MultiModeHead(seed)
        model.mod.register_forward_pre_hook(logits_only,with_kwargs=True)
    if sum(p.numel() for p in model.parameters())!=COUNTS[architecture]:raise ValueError('Multiple-modes count changed')
    ids=[id(p) for _,p in model.named_parameters(remove_duplicate=False)]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate parameter ownership')
    # Keep model.architecture/study_architecture: native finally/cache cleanup
    # dispatches on those values. The new arm is study metadata, not a rewrite.
    model.multimode_arm=architecture
    return model

def inventory(model):return {n:dict(shape=list(p.shape),parameters=p.numel()) for n,p in model.named_parameters()}

def deployment(arm):
    return dict(architecture=arm,parameters=COUNTS[arm],native='state_layerwise',
        science=SCIENCE if arm=='modes' else None,whole_model=True)
