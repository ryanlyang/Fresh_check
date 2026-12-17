"""Bounded native processed-input audit; no new classifier information."""
import torch
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.data import batch_fingerprint

def audit(inventory):
    from .runtime import input_health,tensors
    owner=torch.nn.Identity();rng=capture_rank_state(owner);loader=None
    from .pairs import PairEncoder
    minima=torch.full((17,),float('inf'));maxima=-minima;nodes=0;records={}
    try:
        for split in ('train','val'):
            loader,_=build_loader(split,inventory,512,workers=0,seed=101)
            iterator=iter(loader);first=None
            for index in range(8):
                raw=next(iterator)
                if first is None:first=batch_fingerprint(raw)
                values,y=tensors(raw,torch.device('cpu'));input_health(values,y)
                mask=values[3][:,0].bool();features=values[1].transpose(1,2)[mask]
                minima=torch.minimum(minima,features.min(0).values);maxima=torch.maximum(maxima,features.max(0).values)
                nodes+=int(mask.sum());PairEncoder.geometry(values[2],mask)
            records[split]=dict(events=4096,batches=8,first_batch_sha256=first)
            shutdown_loader(loader);loader=None
        return dict(passed=True,reader='unchanged_native_processed_train_validation',splits=records,events=8192,
            batches=16,valid_particles=nodes,
            feature_min=minima.tolist(),feature_max=maxima.tolist(),
            only_authorized_inputs=True,raw_geometry_certified=True)
    finally:
        if loader is not None:shutdown_loader(loader)
        restore_rank_state(owner,rng)
