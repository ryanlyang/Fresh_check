import copy
import math
from part_ev_ideas_tigris.active_probe import POLICY
from tests.tigris_identity_fixtures import post_forward


def proof(ctx,spec,arm,*,amp):
    if arm=='candidate' and amp:
        from tests.modes_tigris_component_fixtures import proof as components
        return components(ctx,spec)
    layout=copy.deepcopy(spec['identity_inventory'])
    for n,m in spec['model_inventories'][arm].items():layout['tensors'][n]=dict(shape=m['shape'],dtype='torch.float32',role='parameter')
    prefix='amp_' if amp else '';p=ctx.config.PARITY
    def error(shape,kind):
        return dict(shape=shape,dtype='torch.float32',max_abs_error=0.,max_tolerance_ratio=0.,mismatched_elements=0,
            elements=math.prod(shape),rtol=p[prefix+kind+'_rtol'],atol=p[prefix+kind+'_atol'])
    return dict(passed=True,policy=copy.deepcopy(POLICY),arm=arm,amp=amp,initial_exact=True,inventory=layout,
        trials=[dict(name=n,full_restore_exact=True,rng_restore_exact=True,gradients_cleared=True,
            parameters_unchanged=True,optimizer_unchanged=True,inputs_unchanged=True) for n in POLICY['warmup']+POLICY['trials']],
        comparisons={label:dict(trials=pair,rng_exact=True,
            features={n:error(shape,'forward') for n,shape in dict(logits=[4,10],loss=[],z=[4,128]).items()},
            gradients={n:error(m['shape'],'gradient') for n,m in spec['model_inventories'][arm].items()},
            post_forward_state=post_forward(layout,ctx.config.IDENTITY_POLICY)) for label,pair in POLICY['comparisons'].items()})
