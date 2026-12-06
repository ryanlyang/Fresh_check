"""Complete named per-rank active evidence, never a real CUDA admission."""
import copy
import math
from part_ev_modes.config import ACTIVE_PROBE_POLICY,IDENTITY_POLICY,PARITY
from tests.tigris_identity_fixtures import post_forward


def proof(spec,arm,*,amp,rank):
    if arm=='modes' and amp:
        from tests.modes_component_fixtures import proof as components
        return components(spec,rank=rank)
    layout=copy.deepcopy(spec['identity_inventory'])
    for n,m in spec['model_inventories'][arm].items():
        layout['tensors'][n]=dict(shape=m['shape'],dtype='torch.float32',role='parameter')
    prefix='amp_' if amp else ''
    def error(shape,kind):
        return dict(shape=shape,dtype='torch.float32',max_abs_error=0.,max_tolerance_ratio=0.,mismatched_elements=0,
            elements=math.prod(shape),rtol=PARITY[prefix+kind+'_rtol'],atol=PARITY[prefix+kind+'_atol'],
            worst_index=[0]*len(shape),actual_at_worst=0.,expected_at_worst=0.)
    return dict(passed=True,policy=copy.deepcopy(ACTIVE_PROBE_POLICY),arm=arm,amp=amp,rank=rank,
        world_size=2,local_events=2,initial_exact=True,inventory=layout,
        trials=[dict(name=n,full_restore_exact=True,rng_restore_exact=True,gradients_cleared=True,
            parameters_unchanged=True,optimizer_unchanged=True,scaler_unchanged=True,inputs_unchanged=True)
            for n in ACTIVE_PROBE_POLICY['warmup']+ACTIVE_PROBE_POLICY['trials']],
        comparisons={label:dict(trials=pair,rng_exact=True,
            features={n:error(shape,'forward') for n,shape in dict(logits=[2,10],loss=[],z=[2,128]).items()},
            gradients={n:error(m['shape'],'gradient') for n,m in spec['model_inventories'][arm].items()},
            post_forward_state=post_forward(layout,IDENTITY_POLICY))
            for label,pair in ACTIVE_PROBE_POLICY['comparisons'].items()})
