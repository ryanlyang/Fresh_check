"""Synthetic complete v2 evidence for admission mutation tests, not GPU proof."""
import copy
import math
from part_ev_ideas_tigris.component_probe import KIND,HEAD_NAMES,create
from tests.tigris_identity_fixtures import post_forward


def proof(ctx,spec):
    rank,world,local=0,1,4
    POLICY=ctx.config.SCIENCE['active_probe'];IDENTITY_POLICY=ctx.config.IDENTITY_POLICY;limits=create(ctx).limits
    p=POLICY['modes_amp'];params=spec['model_inventories']['candidate']
    layout=copy.deepcopy(spec['identity_inventory'])
    for n,m in params.items():layout['tensors'][n]=dict(shape=m['shape'],dtype='torch.float32',role='parameter')
    def error(shape,dtype,precision,kind):
        return dict(shape=shape,dtype=dtype,**limits(precision,kind),max_abs_error=0.,max_tolerance_ratio=0.,
            mismatched_elements=0,elements=math.prod(shape),worst_index=[0]*len(shape),actual_at_worst=0.,expected_at_worst=0.)
    def trials(names):
        return [dict(name=n,full_restore_exact=True,rng_restore_exact=True,gradients_cleared=True,
            parameters_unchanged=True,optimizer_unchanged=True,scaler_unchanged=True,inputs_unchanged=True) for n in names]
    def comparison(features,gradients,precision='amp',state=True):
        row=dict(features={n:error(*m,precision,'forward') for n,m in features.items()},
            gradients={n:error(*m,precision,'gradient') for n,m in gradients.items()})
        if state:row.update(rng_exact=True,post_forward_state=post_forward(layout,IDENTITY_POLICY))
        return row
    full={n:(m['shape'],'torch.float32') for n,m in params.items()};body={n:m for n,m in full.items() if n not in HEAD_NAMES}
    forward=dict(z=([local,128],'torch.float16'),logits=([local,10],'torch.float32'),loss=([],'torch.float32'))
    fixtures=[]
    for particles in p['particles']:
        f=dict(particles=particles,local_events=local,input_dtype='torch.float16',trials=trials(p['warmups']+p['trials']),
            sources={n:dict(z_sha256='a'*64,dz_sha256=('b' if n.startswith('A') else 'c')*64,
                all_gradients_nonzero=True,prototype_rows_active=True) for n in p['trials']},
            repeats={n:comparison(forward,full) for n in p['variants']},
            checkpoint={n:[comparison(forward,full) for _ in range(2)] for n in p['checkpoint_pairs']},
            legacy_combined={n:[dict(**comparison(forward,full),gradient_role=p['legacy_gradient_role'],within_old_gradient_bounds=True)
                for _ in range(2)] for n in p['legacy_pairs']},heads={},head_source_links={})
        for mode,precision in p['head_precisions'].items():
            dtype='torch.float16' if mode=='incoming' else 'torch.float32' if mode=='fp32' else 'torch.float64'
            master='torch.float64' if mode=='fp64' else 'torch.float32'
            hf=dict(input=([local,128],dtype),logits=([local,10],master),loss=([],master))
            hg=dict(z=([local,128],dtype),**{n:(params[n]['shape'],master) for n in HEAD_NAMES})
            f['heads'][mode]=dict(trials=trials(p['head_warmups']+p['head_trials']),
                comparisons={n:comparison(hf,hg,precision,state=False) for n in ('a','b')},
                repeats={n:comparison(hf,hg,precision,state=False) for n in ('production','oracle')})
            if mode=='incoming':f['head_source_links']={n:comparison(hf,hg,state=False) for n in p['head_trials']}
        bridge=dict(trials=trials(p['bridge_warmups']+p['bridge_trials']),signals={},
            source_matches={n:comparison({'z':forward['z']},body) for n in p['bridge_trials']},
            checkpoint_pairs={n:comparison({'z':forward['z']},body) for n in ('A_a','A_b','D_a','D_b')},
            residuals={n:comparison({},body,state=False) for n in ('a_A','a_B','b_A','b_B')})
        for name in p['bridge_trials']:
            source,repeat,target=name.split('_');origin=source+'_'+repeat
            bridge['signals'][name]=dict(source=origin,target=target,sha256=f['sources'][origin]['dz_sha256'],
                shape=[local,128],dtype='torch.float16',exact_injected=True,exact_retained=True)
        f['bridge']=bridge;fixtures.append(f)
    return dict(passed=True,kind=KIND,policy=copy.deepcopy(POLICY),arm='candidate',amp=True,rank=rank,
        world_size=world,initial_exact=True,inventory=layout,fixtures=fixtures,
        normalization=dict(native_batchnorm=True,syncbatchnorm_modules=0,ddp=False),
        legacy_gradients_within_old_bounds=True,legacy_gradient_max_tolerance_ratio=0.)
