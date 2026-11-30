"""Two shared role-query stages; actual second-stage probabilities are returned."""
import torch
from torch import nn
from torch.nn import functional as F
from .attention import StableNorm, attention, dtype_of
from .precision import observe
from .scopes import scope

class DecoderStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm,self.source_norm,self.ffn_norm=StableNorm(),StableNorm(),StableNorm()
        self.query=nn.Linear(128,128)
        self.key=nn.Linear(128,128,bias=False)
        self.value,self.output=nn.Linear(128,128),nn.Linear(128,128)
        self.fc1,self.fc2=nn.Linear(128,512),nn.Linear(512,128)

    def forward(self,queries,hidden,valid):
        source=self.source_norm(hidden.masked_fill(~valid[...,None],0))
        q=self.query(self.query_norm(queries)).unflatten(-1,(8,16))
        k=self.key(source).unflatten(-1,(8,16))
        v=self.value(source).unflatten(-1,(8,16))
        message,probs=attention(q,k,v,valid)
        out=observe('query_residual',queries+self.output(message).to(queries.dtype))
        return observe('query_residual',out+self.fc2(F.gelu(self.fc1(self.ffn_norm(out)))).to(out.dtype)),probs

class HypothesisHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.class_embedding=nn.Parameter(torch.empty(10,128))
        self.role_embedding=nn.Parameter(torch.empty(2,128))
        self.stages=nn.ModuleList([DecoderStage(),DecoderStage()])
        self.final_norm=StableNorm()
        self.pair_value=nn.Linear(32,32,bias=False)
        self.hidden=nn.Linear(776,128)
        self.score_output=nn.Linear(128,1,bias=False)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None: nn.init.zeros_(module.bias)
        nn.init.normal_(self.class_embedding,std=.02)
        nn.init.normal_(self.role_embedding,std=.02)
        nn.init.zeros_(self.score_output.weight)

    def decode(self,hidden,context,valid):
        # Only the head sanitizes padding; native raw inputs remain finite.
        dtype=dtype_of(context)
        queries=context.to(dtype)[:,None,None]+self.class_embedding.to(dtype)[None,:,None]+self.role_embedding.to(dtype)[None,None]
        for i,stage in enumerate(self.stages):
            with scope('decoder_'+str(i)):queries,probabilities=stage(queries,hidden,valid)
        return self.final_norm(queries),probabilities[:,:,0],probabilities[:,:,1]

    def score(self,context,queries,pooled,mass):
        with torch.autocast(context.device.type,enabled=False):
            dtype=dtype_of(context)
            z,u,g,m=(t.to(dtype) for t in (context,queries,pooled,mass))
            features=torch.cat((z[:,None].expand(-1,10,-1),u[:,:,0],u[:,:,1],
                u[:,:,0]*u[:,:,1],g.flatten(-2),m),-1)
        observe('scorer_features',features)
        hidden=F.gelu(self.hidden(features))
        # Deliberate FP32 exception, including in FP16 training. FP64 tests preserved.
        with torch.autocast(context.device.type,enabled=False):
            raw=self.score_output(hidden.to(dtype)).squeeze(-1)
            return observe('correction',raw-raw.mean(-1,keepdim=True))
