"""Same finite-state predicate, one scalar read per device instead of per tensor."""
import math
import torch

@torch.no_grad()
def finite_state(value):
    groups={};scalars=[]
    def visit(item):
        if isinstance(item,torch.Tensor):
            groups.setdefault(item.device,[]).append(torch.isfinite(item).all())
        elif isinstance(item,dict):
            for part in item.values():visit(part)
        elif isinstance(item,(list,tuple)):
            for part in item:visit(part)
        elif isinstance(item,float):scalars.append(math.isfinite(item))
    visit(value)
    verdicts=[bool(torch.stack(flags).all()) for flags in groups.values()]
    return all(scalars) and all(verdicts)
