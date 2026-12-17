"""Native padded input/domain audit, train/validation only."""
import torch
from part_ev_fullscale.data import build_loader,shutdown_loader
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.data import batch_fingerprint
from . import runtime as R

def audit(inventory):
    from .verification import geometry
    owner=torch.nn.Identity();rng=capture_rank_state(owner);rows={};loader=None
    minima=torch.full((17,),float('inf'));maxima=-minima;particles=0
    try:
        for split in ('train','val'):
            loader,_=build_loader(split,inventory,512,workers=0,seed=101);iterator=iter(loader);first=None
            for _ in range(8):
                raw=next(iterator);first=first or batch_fingerprint(raw);xs,y=R.tensors(raw,torch.device('cpu'));R.input_health(xs,y)
                if not bool(geometry(xs[2]).isfinite().all()):raise ValueError('Nonfinite unchanged native padded geometry')
                x=xs[1].transpose(1,2)[xs[3][:,0].bool()];minima=torch.minimum(minima,x.min(0).values);maxima=torch.maximum(maxima,x.max(0).values);particles+=len(x)
            rows[split]=dict(events=4096,batches=8,first_batch_sha256=first)
            shutdown_loader(loader);loader=None
        return dict(passed=True,reader='unchanged_native_padded_inputs',splits=rows,events=8192,batches=16,valid_particles=particles,
          feature_min=minima.tolist(),feature_max=maxima.tolist(),only_authorized_inputs=True,raw_geometry_certified=True)
    finally:
        if loader is not None:shutdown_loader(loader)
        restore_rank_state(owner,rng)
