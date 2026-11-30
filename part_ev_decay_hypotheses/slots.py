"""Three shared competitive updates with attached FP64 physical locality."""
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import locality
from .precision import observe
from .scopes import scope

def neural_dtype(x):return torch.float64 if x.dtype==torch.float64 else torch.float32
def norm(module,x):
    with torch.autocast(x.device.type,enabled=False):return module(x.to(neural_dtype(x)))

class SlotCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.seeds=nn.Parameter(torch.randn(8,128))
        with torch.no_grad():self.seeds.div_(self.seeds.square().mean(-1,keepdim=True).sqrt())
        self.input_norm=nn.LayerNorm(128,eps=1e-5);self.slot_norm=nn.LayerNorm(128,eps=1e-5)
        self.ffn_norm=nn.LayerNorm(128,eps=1e-5)
        self.query=nn.Linear(128,128,bias=False);self.key=nn.Linear(128,128,bias=False);self.value=nn.Linear(128,128,bias=False)
        self.gru=nn.GRUCell(128,128)
        self.fc1=nn.Linear(128,256);self.fc2=nn.Linear(256,128)

    def forward(self,hidden,context,p,valid):
        dtype=neural_dtype(hidden)
        with torch.autocast(hidden.device.type,enabled=False):
            safe=hidden.to(dtype).masked_fill(~valid[...,None],0)
            state=context.to(dtype)[:,None]+self.seeds.to(dtype)[None]
            healthy=torch.isfinite(safe).all()&torch.isfinite(state).all()
        with scope('slot_projections'):
            source=norm(self.input_norm,safe);key=self.key(source);value=self.value(source)
        assignment=None
        for t in range(3):
            with scope('slot_round_'+str(t)):
                query=self.query(norm(self.slot_norm,state))
                with torch.autocast(hidden.device.type,enabled=False):
                    score=torch.einsum('bnd,bsd->bns',key.to(dtype),query.to(dtype))/(128**.5)
                    if t:
                        geometry,h=locality(assignment,p,valid);healthy=healthy&h
                        penalty=torch.cat((torch.zeros_like(geometry[:,:,:1]),.5*geometry[:,:,1:].log1p()),-1).to(dtype)
                        score=score-penalty
                    assignment=score.softmax(-1).masked_fill(~valid[...,None],0)
                    support=assignment.sum(1)
                    update=torch.einsum('bns,bnd->bsd',assignment,value.to(dtype))/(support[...,None]+1e-6)
                    with scope('gru'):state=self.gru(update.reshape(-1,128),state.reshape(-1,128)).view_as(state)
                    observe('slot_scores',score)
                residual=self.fc2(F.gelu(self.fc1(norm(self.ffn_norm,state))))
                with torch.autocast(hidden.device.type,enabled=False):
                    state=state+residual.to(dtype);observe('slot_state',state)
                    healthy=healthy&torch.isfinite(score).all()&torch.isfinite(state).all()&torch.isfinite(update).all()
        return state,assignment,healthy
