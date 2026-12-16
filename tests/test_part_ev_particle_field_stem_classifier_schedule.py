"""Inherited substantive baseline checks, applied to the independent stem variant."""
"""Actual Ranger/CPU scaler at a schedule boundary; no production exposure."""
from copy import deepcopy
import pytest
import torch
from part_ev_particle_field_stem_classifier import runtime as R,restart as S
from part_ev_particle_field_stem_classifier.config import recipe
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_fullscale.protocol import learning_rate

@pytest.mark.parametrize('milestone',range(700000,1000000,20000))
def test_all_fifteen_original_attempt_index_milestones(milestone):
    factor=.01**(1/15);decays=(milestone-700000)//20000
    assert learning_rate(milestone-1,recipe())==.001*factor**decays
    assert learning_rate(milestone,recipe())==.001*factor**(decays+1)

def test_actual_overflow_on_lr_drop_changes_attempt_lr_but_no_successful_optimizer_state():
    class Tiny(torch.nn.Module):
        def __init__(self):super().__init__();self.map=torch.nn.Linear(17,10)
        def forward(self,points,features,vectors,mask):return self.map(features.mean(-1))
    torch.manual_seed(123);model=Tiny();opt=build_optimizer(model,recipe())
    scaler=torch.amp.GradScaler('cpu',enabled=True)
    xs,y=R.tensors(R.fixed_batch(10,3),torch.device('cpu'))
    first=R.step(model,opt,scaler,xs,y,699999,amp=False)
    before=deepcopy(opt.state_dict());weights=deepcopy(model.state_dict())
    scale=scaler.get_scale();row=R.step(model,opt,scaler,xs,y,700000,amp=False,inject_overflow=True)
    assert first['lookahead']==row['lookahead']==1 and row['attempt']==700001 and row['skipped']==1
    assert row['scale']==scale/2 and row['learning_rate']==learning_rate(700000,recipe())<first['learning_rate']
    after=deepcopy(opt.state_dict())
    for a,b in zip(after['inner']['param_groups'],before['inner']['param_groups']):a['lr']=b['lr']
    S.compare(after,before,exact=True);S.compare(model.state_dict(),weights,exact=True)
