"""Original model/initializer with only the approved persistent stem scope."""
import torch
from torch import nn
from torch.nn import functional as F
from part_ev_particle_field import model as original
from .config import SCIENCE,CLASSES,COUNTS
from .precision_policy import VERSION

class StemLinear(nn.Linear):
    def forward(self,value):
        # FP32 production inputs/masters; preserve full FP64 mathematical tests.
        with torch.autocast(value.device.type,enabled=False):
            return F.linear(value,self.weight,self.bias)

class ParticleFieldStemTransformer(original.ParticleFieldTransformer):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.install_stem_profile()

    def install_stem_profile(self):
        self.embed1.__class__=StemLinear;self.embed2.__class__=StemLinear
        self.training_precision_profile=VERSION;self.validate_buffers()

    def validate_buffers(self):
        super().validate_buffers()
        if (getattr(self,'training_precision_profile',None)!=VERSION
                or type(self.embed1) is not StemLinear or type(self.embed2) is not StemLinear):
            raise ValueError('Approved persistent Tigris stem precision profile required')

def build_model(arm='candidate',*,seed=101,trim=True,checkpointed=True):
    model=original.build_model(arm,seed=seed,trim=trim,checkpointed=checkpointed)
    if arm=='candidate':
        # Reuse the same objects, parameter ordering, buffers and initializer;
        # no constructor, parameter replacement or additional RNG draw.
        model.__class__=ParticleFieldStemTransformer
        model.install_stem_profile()
    return model

inventory=original.inventory
ParticleFieldTransformer=ParticleFieldStemTransformer

def deployment():
    row=original.deployment()
    row.update(schema='particle_field_stem_deployment_v1',science=SCIENCE,
        parameters=COUNTS['candidate'],classes=CLASSES,training_precision_profile=VERSION)
    return row
