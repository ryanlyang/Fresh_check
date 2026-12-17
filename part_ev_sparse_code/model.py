"""Fresh full noncompact all-eight LW State-EV with only its particle FFNs changed."""
import torch
from part_ev_fullscale.model import ParticleTransformerWrapper
from part_ev_state_compare.model import build_model as reference,state_branches
from .block import SparseCodingBlock
from .config import COUNTS,SCIENCE

def validate_inputs(points,features,vectors,mask):
    if mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[-1]<=128:raise ValueError('Native mask/capacity')
    b,_,n=mask.shape
    if any(t.shape!=(b,c,n) for t,c in zip((points,features,vectors),(2,17,4))):raise ValueError('Native tensor shapes')
    if mask.dtype!=torch.bool and not bool((mask.isfinite()&((mask==0)|(mask==1))).all()):raise ValueError('Finite binary mask required')
    valid=mask[:,0].bool()
    if not bool(valid.any(-1).all()):raise ValueError('Empty jet')
    if any(not bool(t.isfinite().all()) for t in (points,features,vectors)):raise FloatingPointError('Native wrapped slots must remain finite')
    return valid

class SparseWrapper(ParticleTransformerWrapper):
    def validate_buffers(self):
        if len(self.mod.blocks)!=8 or len(self.mod.cls_blocks)!=2:raise ValueError('Native depth changed')
        if self.sparse_arm!='control' and any(not isinstance(b,SparseCodingBlock) or b.coding.mode!=self.sparse_arm for b in self.mod.blocks):raise ValueError('Coding topology/control changed')
        if any(s is None or s.chunk_size!=64 or s.output.shape!=(8,16,32) for s in state_branches(self)):raise ValueError('Full State-EV topology changed')
    def fixed_buffers(self):return {}
    def forward(self,points,features,vectors,mask):
        valid=validate_inputs(points,features,vectors,mask)
        if self.mod.trimmer.enabled and not self.training:
            expected=torch.arange(valid.shape[-1],device=valid.device)[None]<valid.sum(-1,keepdim=True)
            if not torch.equal(valid,expected):raise ValueError('Native evaluation trimming requires prefix-valid mask')
        return super().forward(points,features,vectors,mask.bool())

def build_model(architecture='candidate',*,seed=101,trim=True,checkpointed=True):
    mode={'candidate':'full','diagonal':'diagonal','one_step':'one_step','control':'control'}.get(architecture)
    if mode is None:raise ValueError('Unknown sparse-code architecture')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);model=reference('state_layerwise',seed=seed,trim=trim,use_amp=False)
        if mode!='control':
            for i,b in enumerate(model.mod.blocks):SparseCodingBlock.from_native(b,index=i,checkpointed=checkpointed,mode=mode)
    model.__class__=SparseWrapper;model.sparse_arm=mode
    expected=COUNTS.get(architecture,2327470 if mode=='one_step' else COUNTS['candidate'])
    if sum(p.numel() for p in model.parameters())!=expected:raise ValueError('Sparse-code parameter inventory')
    if architecture=='candidate' and len(list(model.parameters()))!=293:raise ValueError('Expected293 candidate tensors')
    model.validate_buffers();return model

def inventory(model):return [dict(name=n,shape=list(p.shape),dtype=str(p.dtype),parameters=p.numel()) for n,p in model.named_parameters()]
def deployment(arm='candidate'):return dict(architecture=arm,parameters=COUNTS[arm],science=SCIENCE)

def nonzero_clone(model,seed):
    generator=torch.Generator().manual_seed(seed+9000)
    with torch.no_grad():
        for branch in state_branches(model):branch.output.copy_(torch.randn(branch.output.shape,generator=generator)*.02)
    return model
