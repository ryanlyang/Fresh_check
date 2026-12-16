"""Original initializer with the approved persistent stem/classifier FP32 scope."""
import torch
from torch import nn
from torch.nn import functional as F
from part_ev_particle_field import model as original
from .config import SCIENCE,CLASSES,COUNTS
from .precision_policy import VERSION

class ScopedFP32Linear(nn.Linear):
    def forward(self,value):
        # FP32 production inputs/masters; preserve full FP64 mathematical tests.
        with torch.autocast(value.device.type,enabled=False):
            return F.linear(value,self.weight,self.bias)

class ParticleFieldStemClassifierTransformer(original.ParticleFieldTransformer):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.install_precision_profile()

    def install_precision_profile(self):
        for name in ('embed1','embed2','classifier1','classifier2'):
            getattr(self,name).__class__=ScopedFP32Linear
        self.training_precision_profile=VERSION;self.validate_buffers()

    def validate_buffers(self):
        super().validate_buffers()
        if (getattr(self,'training_precision_profile',None)!=VERSION
                or any(type(getattr(self,n)) is not ScopedFP32Linear for n in ('embed1','embed2','classifier1','classifier2'))):
            raise ValueError('Approved persistent Tigris stem/classifier precision profile required')

def build_model(arm='candidate',*,seed=101,trim=True,checkpointed=True):
    model=original.build_model(arm,seed=seed,trim=trim,checkpointed=checkpointed)
    if arm=='candidate':
        # Reuse the same objects, parameter ordering, buffers and initializer;
        # no constructor, parameter replacement or additional RNG draw.
        model.__class__=ParticleFieldStemClassifierTransformer
        model.install_precision_profile()
    return model

inventory=original.inventory
ParticleFieldTransformer=ParticleFieldStemClassifierTransformer

def deployment():
    row=original.deployment()
    row.update(schema='particle_field_stem_classifier_deployment_v1',science=SCIENCE,
        parameters=COUNTS['candidate'],classes=CLASSES,training_precision_profile=VERSION)
    return row
