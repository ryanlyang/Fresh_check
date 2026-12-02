"""Common-z feature/gradient repeats. No optimizer step or tolerance changes."""
from contextlib import contextmanager
import torch
from part_ev_depth_identity.engine import cpu,compare,bn_snapshot,trace_batchnorm,trace_comparison,tensor_error


def feature_error(expected,actual,*,rtol,atol):
    row=tensor_error(expected,actual,rtol=rtol,atol=atol)
    row.update(max_tolerance_ratio=None,out_of_bounds_elements=None,shape=list(expected.shape))
    if row['finite'] and row['same_shape_dtype']:
        a,b=expected.double(),actual.double()
        ratio=(a-b).abs()/(atol+rtol*a.abs())
        row['max_tolerance_ratio']=float(ratio.max()) if ratio.numel() else 0.
        row['out_of_bounds_elements']=int((ratio>1).sum())
    return row


@contextmanager
def trace_features(base,traced):
    """Low mode mirrors the failed probe's four hooks; tracing adds clones."""
    records={};order=[];layouts={};handles=[]
    stages=([('embedding',base.mod.embed),('pair_bias',base.mod.pair_embed)]
        +[(f'H{i+1}',m) for i,m in enumerate(base.mod.blocks)]) if traced else [('H8',base.mod.blocks[-1])]
    stages += [(f'class_{i}',m) for i,m in enumerate(base.mod.cls_blocks)]
    def save(name,out):
        if not isinstance(out,torch.Tensor):raise ValueError('Unexpected native feature type: '+name)
        order.append(name)
        records.setdefault(name,[]).append(out if not traced or name=='z' else out.detach().clone())
        layouts.setdefault(name,[]).append(dict(shape=list(out.shape),stride=list(out.stride()),
            dtype=str(out.dtype),contiguous=out.is_contiguous(),storage_offset=out.storage_offset()))
    try:
        for name,module in stages:
            handles.append(module.register_forward_hook(lambda m,args,out,n=name:save(n,out)))
        handles.append(base.mod.fc.register_forward_pre_hook(lambda m,args:save('z',args[0])))
        yield records,order,layouts
    finally:
        for handle in handles:handle.remove()


def run_trial(base,optimizer,initial,rng,values,*,capture,restore,precision,amp,traced):
    base.load_state_dict(initial,strict=True);base.zero_grad(set_to_none=True);base.train()
    restore(base,cpu(rng))
    restored=compare(initial,cpu(base.state_dict()));rng_restored=compare(rng,capture(base))
    if not restored['exact'] or not rng_restored['exact']:raise ValueError('Non-exact immediate diagnostic restoration')
    before_optimizer=cpu(optimizer.state_dict());before_parameters=cpu(dict(base.named_parameters()))
    input_before=cpu(values)
    with trace_features(base,traced) as (features,order,layouts),trace_batchnorm(base,traced) as (bn,bn_order):
        with precision(base,values[0].device,training=amp):
            base(*values)
            if len(features.get('z',[]))!=1:raise ValueError('Native z must execute exactly once')
            loss=features['z'][0].float().square().mean()
        loss.backward()
    expected={'H8','class_0','class_1','z'}
    if traced:expected|={'embedding','pair_bias',*{'H'+str(i) for i in range(1,9)}}
    if set(features)!=expected or any(len(rows)!=1 for rows in features.values()):
        raise ValueError('Unexpected native feature call coverage in diagnostic')
    # Native affine-head and new-mode head gradients are deliberately excluded:
    # both executed, but the common-z probe does not use either classifier loss.
    gradients={n:cpu(p.grad) for n,p in base.named_parameters() if not n.startswith('mod.fc.')}
    parameters=cpu(dict(base.named_parameters()))
    checks=dict(initial_restore=restored,rng_restore=rng_restored,
        parameters_unchanged=compare(before_parameters,parameters),
        optimizer_unchanged=compare(before_optimizer,cpu(optimizer.state_dict())),
        inputs_unchanged=compare(input_before,cpu(values)))
    if not all(row['exact'] for row in checks.values()):raise ValueError('Diagnostic changed inputs/parameters/optimizer')
    return dict(features=cpu(features),feature_order=order,feature_layouts=layouts,loss=cpu(loss),gradients=gradients,
        parameters={n:p for n,p in parameters.items() if not n.startswith('mod.fc.')},
        buffers=bn_snapshot(base),rng=cpu(capture(base)),trace=cpu(bn),bn_order=bn_order,checks=checks,
        missing_gradients=[n for n,g in gradients.items() if g is None])


def compare_trials(left,right,bounds):
    forward=dict(rtol=bounds['forward_rtol'],atol=bounds['forward_atol'])
    features={};first_exact=first_bound=None
    keys=list(dict.fromkeys(left['feature_order']))
    for key in keys:
        a,b=left['features'].get(key,[]),right['features'].get(key,[])
        equal_calls=len(a)==len(b)==1
        rows=[feature_error(x,y,**forward) for x,y in zip(a,b)]
        features[key]=dict(calls_left=len(a),calls_right=len(b),comparisons=rows,
            layouts_left=left.get('feature_layouts',{}).get(key,[]),
            layouts_right=right.get('feature_layouts',{}).get(key,[]))
        if first_exact is None and (not equal_calls or any(not r['exact'] for r in rows)):first_exact=key
        if first_bound is None and (not equal_calls or any(not r['within_forward_bounds'] for r in rows)):first_bound=key
    extra_right=sorted(set(right['features'])-set(left['features']))
    if extra_right and first_exact is None:first_exact=extra_right[0]
    if extra_right and first_bound is None:first_bound=extra_right[0]
    row=dict(features=features,extra_right_features=extra_right,first_exact_feature_difference=first_exact,
        first_out_of_bound_feature=first_bound,
        gradients=compare(left['gradients'],right['gradients'],rtol=bounds['gradient_rtol'],atol=bounds['gradient_atol']),
        loss=compare(left['loss'],right['loss'],**forward),parameters=compare(left['parameters'],right['parameters']),
        # Even in AMP, BN stats use the donor's original FP32 bounds.
        buffers=compare(left['buffers'],right['buffers'],rtol=bounds['stats_rtol'],atol=bounds['stats_atol']),
        rng=compare(left['rng'],right['rng']))
    if left['trace'] or right['trace']:
        trace=trace_comparison(left['trace'],right['trace'],left['bn_order'])
        # Keep actual forward/AMP bounds on BN activation comparisons as well.
        # The helper's before/after running-stat comparisons stay FP32-bounded.
        for entry in trace['modules']:
            name=entry['module']
            for comparison,a,b in zip(entry['comparisons'],left['trace'].get(name,[]),right['trace'].get(name,[])):
                for key in ('input','output'):comparison[key]=feature_error(a[key],b[key],**forward)
        row['batchnorm_trace']=trace
    return row


def experiment(R,V,device,rank,world,*,capture,restore,precision,amp=False,traced=False,stop=lambda:None):
    native,_,native_opt,_=R.fresh('control',device,world,trim=True)
    initial_rng=cpu(capture(native))
    modes,_,modes_opt,_=R.fresh('modes',device,world,trim=True)
    if not compare(initial_rng,cpu(capture(modes)))['exact']:raise ValueError('Initial native RNG differs')
    shared=lambda m:{n:cpu(t) for n,t in m.state_dict().items() if not n.startswith('mod.fc.')}
    initial_equal=compare(shared(native),shared(modes))
    if not initial_equal['exact']:raise ValueError('Shared native initialization differs')
    # Match the failed donor probe exactly, including nonzero native State-EV.
    R.seed_everything(190);V.activate(native)
    state=modes.state_dict();state.update({n:t for n,t in native.state_dict().items() if not n.startswith('mod.fc.')})
    modes.load_state_dict(state,strict=True)
    if not compare(shared(native),shared(modes))['exact']:raise ValueError('Native copy differs')
    values,_=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device)
    starts={};rngs={}
    for arm,base in (('native',native),('modes',modes)):
        base.train();base.mod.trimmer._counter=5;R.seed_everything(601+rank)
        starts[arm]=cpu(base.state_dict());rngs[arm]=cpu(capture(base))
    if not compare(rngs['native'],rngs['modes'])['exact']:raise ValueError('Probe-start RNG differs')
    rows={}
    for name,arm,base,opt in [('native_a','native',native,native_opt),('modes_a','modes',modes,modes_opt),
                            ('native_b','native',native,native_opt),('modes_b','modes',modes,modes_opt)]:
        stop()
        rows[name]=run_trial(base,opt,starts[arm],rngs[arm],values,capture=capture,restore=restore,
            precision=precision,amp=amp,traced=traced)
    # Construct the native twin only AFTER the original-order comparisons.
    twin,_,twin_opt,_=R.fresh('control',device,world,trim=True)
    for name in ('fresh_native_a','fresh_native_b'):
        stop()
        rows[name]=run_trial(twin,twin_opt,starts['native'],rngs['native'],values,capture=capture,restore=restore,
            precision=precision,amp=amp,traced=traced)
    prefix='amp_' if amp else ''
    bounds={key:V.PARITY[prefix+key] for key in ('forward_rtol','forward_atol','gradient_rtol','gradient_atol')}
    bounds.update(stats_rtol=V.PARITY['forward_rtol'],stats_atol=V.PARITY['forward_atol'])
    pairs=[('native_repeat','native_a','native_b'),('native_vs_modes','native_a','modes_a'),
        ('modes_repeat','modes_a','modes_b'),('native_vs_modes_repeat','native_b','modes_b'),
        ('native_vs_fresh_native','native_a','fresh_native_a'),('fresh_native_repeat','fresh_native_a','fresh_native_b')]
    contrasts={label:compare_trials(rows[a],rows[b],bounds) for label,a,b in pairs}
    peers=R.gather({n:r['buffers'] for n,r in rows.items()},world)
    return dict(amp=amp,instrumentation='stage_and_batchnorm_trace' if traced else 'low',
        initial_native_identity=initial_equal,bounds_for_description_only=bounds,
        restorations={n:r['checks'] for n,r in rows.items()},contrasts=contrasts,
        replica_buffers={n:compare(peers[0][n],peers[-1][n]) for n in rows},
        missing_gradients={n:r['missing_gradients'] for n,r in rows.items()},
        batch_shapes=[list(v.shape) for v in values],optimizer_steps=0,compares_classifier_logits=False)


def concise(phase):
    return dict(amp=phase['amp'],instrumentation=phase['instrumentation'],
        exact_restores_and_no_mutations=all(r['exact'] for trial in phase['restorations'].values() for r in trial.values()),
        missing_gradients=phase['missing_gradients'],replica_buffers_exact=all(r['exact'] for r in phase['replica_buffers'].values()),
        comparisons={name:dict(first_exact_feature_difference=row['first_exact_feature_difference'],
            first_out_of_bound_feature=row['first_out_of_bound_feature'],
            feature_errors={key:value['comparisons'] for key,value in row['features'].items()},
            gradients_within_existing_bound=row['gradients']['within_forward_bounds'],
            worst_gradients=row['gradients']['largest_errors'][:3],parameters_exact=row['parameters']['exact'],
            maximum_bn_error=row['buffers']['max_abs'],bn_within_existing_fp32_bound=row['buffers']['within_forward_bounds'],
            rng_exact=row['rng']['exact'],
            first_bn_input_difference=row.get('batchnorm_trace',{}).get('first_input_difference'),
            first_bn_output_difference=row.get('batchnorm_trace',{}).get('first_output_difference'))
            for name,row in phase['contrasts'].items()})
