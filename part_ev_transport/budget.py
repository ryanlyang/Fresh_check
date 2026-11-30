"""Globally context-conditioned positive sender capacities, not hard quotas."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .precision import observe
from .scopes import scope

class SenderBudget(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(256,32)
        self.output=nn.Linear(32,8,bias=False)
        nn.init.xavier_uniform_(self.input.weight);nn.init.zeros_(self.input.bias)
        nn.init.normal_(self.output.weight,0,.02)
        self.gate=nn.Parameter(torch.full((8,),math.log(.1/.9)))

    def forward(self,query,valid):
        dtype=torch.float64 if query.dtype==torch.float64 else torch.float32
        with scope('budget_context'),torch.autocast(query.device.type,enabled=False):
            safe=query.transpose(0,1).to(dtype).masked_fill(~valid[...,None],0)
            state=F.layer_norm(safe,(128,),eps=1e-5).masked_fill(~valid[...,None],0)
            count=valid.sum(-1,keepdim=True).to(dtype)
            context=state.sum(1,keepdim=True)/count[...,None]
            features=torch.cat((state,context.expand_as(state)),-1)
            observe('budget_context',features)
        with scope('budget_hidden'):hidden=F.gelu(self.input(features))
        with scope('budget_output'),torch.autocast(query.device.type,enabled=False):
            logits=self.output(hidden.to(dtype)).transpose(1,2)
            logits=logits.masked_fill(~valid[:,None,:],-float('inf'))
            log_pi=F.log_softmax(logits,-1)
            log_c=torch.logaddexp(torch.full_like(log_pi,math.log(.05)),
                math.log(.95)+count.log().unsqueeze(1)+log_pi)
            log_c=log_c.masked_fill(~valid[:,None,:],0)
            observe('budget',log_c)
            healthy=torch.isfinite(safe).all()&torch.isfinite(log_c).all()&torch.isfinite(self.gate).all()
            return log_c,healthy
