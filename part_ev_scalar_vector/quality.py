"""Bounded native processed-input audit; no new classifier information."""
import torch
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.data import batch_fingerprint

def audit(inventory):
    from .runtime import input_health,tensors
    owner=torch.nn.Identity();rng=capture_rank_state(owner);loader=None
    minima=torch.full((17,),float('inf'));maxima=-minima;nodes=0
    try:
        loader,_=build_loader('train',inventory,512,workers=0,seed=101)
        iterator=iter(loader);first=None
        for index in range(20):
            raw=next(iterator)
            if first is None:first=batch_fingerprint(raw)
            values,y=tensors(raw,torch.device('cpu'));input_health(values,y)
            mask=values[3][:,0].bool();features=values[1].transpose(1,2)[mask]
            minima=torch.minimum(minima,features.min(0).values);maxima=torch.maximum(maxima,features.max(0).values)
            nodes+=int(mask.sum())
        return dict(passed=True,reader='unchanged_native_processed_train',events=20*512,
            batches=20,valid_particles=nodes,first_batch_sha256=first,
            feature_min=minima.tolist(),feature_max=maxima.tolist(),
            only_authorized_inputs=True,raw_geometry_certified=False)
    finally:
        if loader is not None:shutdown_loader(loader)
        restore_rank_state(owner,rng)
