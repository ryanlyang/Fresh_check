"""Small typed raw-evidence fixtures; no GPU, model, data or production writes."""
import copy


def inventory():
    return dict(tensors={
        'x':dict(shape=[1],dtype='torch.float32',role='parameter'),
        'y':dict(shape=[1],dtype='torch.float32',role='parameter'),
        'bn.running_mean':dict(shape=[1],dtype='torch.float32',role='buffer'),
        'bn.running_var':dict(shape=[1],dtype='torch.float32',role='buffer'),
        'bn.num_batches_tracked':dict(shape=[],dtype='torch.int64',role='buffer')},
        batchnorm_running_stats={f'bn.{n}':dict(module='bn',buffer=n) for n in ('running_mean','running_var')})


def post_forward(layout,policy):
    return dict(inventory=copy.deepcopy(layout),policy=copy.deepcopy(policy),
        exact_keys=sorted(set(layout['tensors'])-set(layout['batchnorm_running_stats'])),
        batchnorm_errors={n:dict(max_abs_error=0.,max_tolerance_ratio=0.,exact=True)
            for n in layout['batchnorm_running_stats']})


def transport_repeat(layout,pipeline,*,amp):
    from part_ev_transport.config import PARITY,IDENTITY_POLICY,IDENTITY_PROBE_POLICY
    prefix='amp_' if amp else ''
    def error(shape,kind):
        import math
        return dict(shape=shape,dtype='torch.float32',exact=True,max_abs_error=0.,max_tolerance_ratio=0.,
            mismatched_elements=0,elements=math.prod(shape),rtol=PARITY[prefix+kind+'_rtol'],atol=PARITY[prefix+kind+'_atol'])
    trials=[dict(name=n,calls={k:1 for k in pipeline},exact_restore=True,rng_restore_exact=True,
        parameters_unchanged=True,gradients_cleared=True)
        for n in IDENTITY_PROBE_POLICY['warmup_trials']+IDENTITY_PROBE_POLICY['measured_trials']]
    comparisons={label:dict(trials=names,rng_exact=True,
        features={n:error([8,10] if n=='logits' else [] if n=='loss' else [9,8,128],'forward')
            for n in ('logits','loss',*[f'particle_{i}' for i in range(8)])},
        gradients={n:error(m['shape'],'gradient') for n,m in layout['tensors'].items() if m['role']=='parameter'},
        post_forward_state=post_forward(layout,IDENTITY_POLICY))
        for label,names in IDENTITY_PROBE_POLICY['comparisons'].items()}
    return dict(passed=True,amp=amp,policy=copy.deepcopy(IDENTITY_PROBE_POLICY),initial_exact=True,
        optimizer_steps=0,retries=0,warmups_per_model=1,full_restores_exact=True,gradients_cleared=True,
        identity_inventory=copy.deepcopy(layout),trials=trials,comparisons=comparisons)
