"""Measure every mismatch; no relaxed comparison can authorize production."""
import copy
import math
from contextlib import contextmanager
import numpy as np
import torch

def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().to('cpu',copy=True)
    if isinstance(value,np.ndarray):return value.copy()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(cpu(v) for v in value)
    return copy.deepcopy(value)

def tensor_error(expected,actual,*,rtol=1e-5,atol=1e-6):
    row=dict(exact=False,finite=False,same_shape_dtype=False,max_abs=None,within_forward_bounds=False,
        differing_elements=None,expected_dtype=str(getattr(expected,'dtype',None)),
        actual_dtype=str(getattr(actual,'dtype',None)))
    if not isinstance(actual,torch.Tensor) or expected.shape!=actual.shape or expected.dtype!=actual.dtype:return row
    a,b=expected.detach().cpu(),actual.detach().cpu();row['same_shape_dtype']=True
    row['finite']=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    row['exact']=bool(torch.equal(a,b)) and row['finite']
    row['differing_elements']=int((a!=b).sum())
    if not row['finite']:return row
    error=(a.double()-b.double()).abs()
    if not error.isfinite().all():row['finite']=False;return row
    floating=a.is_floating_point()
    row['within_forward_bounds']=bool((error<=atol+rtol*a.double().abs()).all()) if floating else row['exact']
    row['max_abs']=float(error.max()) if error.numel() else 0.
    if error.numel():
        index=int(error.reshape(-1).argmax());left=float(a.reshape(-1)[index]);right=float(b.reshape(-1)[index])
        row.update(worst_flat_index=index,expected_at_worst=left,actual_at_worst=right)
    return row

def compare(expected,actual,*,rtol=1e-5,atol=1e-6):
    rows=[]
    def walk(a,b,path):
        if isinstance(a,np.ndarray):a=torch.as_tensor(a)
        if isinstance(b,np.ndarray):b=torch.as_tensor(b)
        if isinstance(a,torch.Tensor):result=tensor_error(a,b,rtol=rtol,atol=atol)
        elif isinstance(a,dict) and isinstance(b,dict):
            if a.keys()!=b.keys():rows.append(dict(path=path,exact=False,finite=True,max_abs=None,within_forward_bounds=False,detail='keys'))
            for k in a:
                if k in b:walk(a[k],b[k],path+'.'+str(k))
            return
        elif isinstance(a,(list,tuple)) and type(a)==type(b):
            if len(a)!=len(b):rows.append(dict(path=path,exact=False,finite=True,max_abs=None,within_forward_bounds=False,detail='length'))
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,path+f'[{i}]')
            return
        else:
            finite=not isinstance(a,float) or math.isfinite(a) and isinstance(b,(float,int)) and math.isfinite(b)
            exact=type(a)==type(b) and a==b and finite
            result=dict(exact=bool(exact),finite=bool(finite),max_abs=0. if exact else None,within_forward_bounds=bool(exact))
        rows.append(dict(path=path,**result))
    walk(expected,actual,'state')
    bad=[r for r in rows if not r['exact']]
    return dict(exact=all(r['exact'] for r in rows),finite=all(r['finite'] for r in rows),
        within_forward_bounds=all(r['within_forward_bounds'] for r in rows),leaves=len(rows),differing_leaves=len(bad),
        max_abs=max((r['max_abs'] or 0. for r in bad),default=0.),
        first_mismatches=bad[:12],largest_errors=sorted(bad,key=lambda r:r['max_abs'] or 0.,reverse=True)[:12])

def bn_snapshot(base):
    return {n:{key:cpu(getattr(m,key)) for key in ('running_mean','running_var','num_batches_tracked')}
        for n,m in base.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)}

@contextmanager
def trace_batchnorm(base,enabled):
    """GPU clones only in hooks; CPU reads after backward. May perturb timing."""
    records={};order=[];handles=[]
    if enabled:
        for name,module in base.named_modules():
            if not isinstance(module,torch.nn.modules.batchnorm._BatchNorm):continue
            def before(m,args,name=name):
                values=args[0];row=dict(input=values.detach().clone(),input_shape=list(values.shape),
                    input_stride=list(values.stride()),input_contiguous=values.is_contiguous(),
                    before={k:getattr(m,k).detach().clone() for k in ('running_mean','running_var','num_batches_tracked')})
                records.setdefault(name,[]).append(row);order.append(name)
            def after(m,args,out,name=name):
                row=records[name][-1];row.update(output=out.detach().clone(),
                    after={k:getattr(m,k).detach().clone() for k in ('running_mean','running_var','num_batches_tracked')})
            handles.extend((module.register_forward_pre_hook(before),module.register_forward_hook(after)))
    try:yield records,order
    finally:
        for h in handles:h.remove()

def trace_comparison(left,right,order):
    rows=[];first_input=first_output=None
    for name in dict.fromkeys(order):
        a,b=left.get(name,[]),right.get(name,[])
        entry=dict(module=name,calls_left=len(a),calls_right=len(b),calls_equal=len(a)==len(b),comparisons=[])
        for x,y in zip(a,b):
            result={key:tensor_error(x[key],y[key]) for key in ('input','output')}
            result.update(before=compare(x['before'],y['before']),after=compare(x['after'],y['after']),
                input_shape_left=x['input_shape'],input_shape_right=y['input_shape'],
                input_stride_left=x['input_stride'],input_stride_right=y['input_stride'],
                input_contiguous_left=x['input_contiguous'],input_contiguous_right=y['input_contiguous'])
            entry['comparisons'].append(result)
            if first_input is None and not result['input']['exact']:first_input=name
            if first_output is None and not result['output']['exact']:first_output=name
        rows.append(entry)
    return dict(first_input_difference=first_input,first_output_difference=first_output,modules=rows,
        extra_left=sorted(set(left)-set(order)),extra_right=sorted(set(right)-set(order)))

def run_trial(base,optimizer,initial,rng,values,labels,*,R,capture,restore,precision,amp,trace):
    base.load_state_dict(initial,strict=True);base.zero_grad(set_to_none=True);base.train()
    restore(base,cpu(rng))
    restored=compare(initial,cpu(base.state_dict()))
    rng_restored=compare(rng,capture(base));before_optimizer=cpu(optimizer.state_dict())
    before_parameters=cpu(dict(base.named_parameters()));before_bn=bn_snapshot(base)
    input_before=cpu(values);labels_before=cpu(labels)
    with trace_batchnorm(base,trace) as (bn,order),precision(base,labels.device,training=amp):
        prediction=base(*values);loss=torch.nn.functional.cross_entropy(prediction.float(),labels)
        loss.backward()
    final_parameters=cpu(dict(base.named_parameters()))
    gradients={n:cpu(p.grad) for n,p in base.named_parameters() if n in initial}
    # No optimizer/scaler step is performed. These clones mirror the failed
    # equivalence test, not a training/restart trajectory or accuracy study.
    return dict(prediction=cpu(prediction),loss=cpu(loss),parameters=final_parameters,
        buffers=bn_snapshot(base),gradients=gradients,rng=cpu(capture(base)),trace=cpu(bn),trace_order=order,
        initial_restore=restored,rng_restore=rng_restored,
        parameters_unchanged=compare(before_parameters,final_parameters),
        optimizer_unchanged=compare(before_optimizer,cpu(optimizer.state_dict())),before_bn=before_bn,
        inputs_unchanged=compare(input_before,cpu(values)),labels_unchanged=compare(labels_before,cpu(labels)),
        missing_gradients=[n for n,value in gradients.items() if value is None])

def compare_trials(left,right,*,rtol=1e-5,atol=1e-6,gradient_rtol=1e-4,gradient_atol=1e-5):
    shared=[name for name in left['parameters'] if name in right['parameters']]
    result=dict(prediction=compare(left['prediction'],right['prediction'],rtol=rtol,atol=atol),
        loss=compare(left['loss'],right['loss'],rtol=rtol,atol=atol),
        gradients=compare({k:left['gradients'][k] for k in shared},{k:right['gradients'][k] for k in shared},
            rtol=gradient_rtol,atol=gradient_atol),
        parameters=compare({k:left['parameters'][k] for k in shared},{k:right['parameters'][k] for k in shared}),
        buffers=compare(left['buffers'],right['buffers'],rtol=rtol,atol=atol),rng=compare(left['rng'],right['rng']))
    if left['trace'] or right['trace']:result['batchnorm_trace']=trace_comparison(left['trace'],right['trace'],left['trace_order'])
    return result

def experiment(R,V,device,rank,world,*,capture,restore,precision,amp=False,traced=False,stop=lambda:None):
    """Native/routing original construction order; restore each common start."""
    native,_,native_opt,_=R.fresh('control',device,world,trim=True)
    routing,_,routing_opt,_=R.fresh('routing',device,world,trim=True)
    common=list(native.state_dict());initial_equal=compare(cpu(native.state_dict()),
        {n:cpu(routing.state_dict()[n]) for n in common})
    if not initial_equal['exact']:raise ValueError('Models did not start with identical native parameters/buffers')
    with torch.no_grad():
        from importlib import import_module
        # Resolved only after the worker has installed the pinned donor path.
        for state in import_module('part_ev_state_compare.model').state_branches(native):state.output.normal_(std=.02)
    updated=routing.state_dict();updated.update(native.state_dict());routing.load_state_dict(updated,strict=True)
    values,labels=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device)
    initial={};rngs={}
    for arm,base in (('native',native),('routing',routing)):
        base.train();base.mod.trimmer._counter=5;R.seed_everything(601+rank)
        initial[arm]=cpu(base.state_dict());rngs[arm]=cpu(capture(base))
    rows={};checks={}
    for trial,arm,base,opt in [('native_a','native',native,native_opt),('routing_a','routing',routing,routing_opt),
            ('native_b','native',native,native_opt),('routing_b','routing',routing,routing_opt)]:
        stop()
        rows[trial]=run_trial(base,opt,initial[arm],rngs[arm],values,labels,
            R=R,capture=capture,restore=restore,precision=precision,amp=amp,trace=traced)
        checks[trial]={k:rows[trial][k] for k in ('initial_restore','rng_restore','parameters_unchanged','optimizer_unchanged',
            'inputs_unchanged','labels_unchanged')}
    # Only construct the independent native twin AFTER the original-order pair
    # and same-object repeats, so it cannot perturb their initial allocator history.
    twin,_,twin_opt,_=R.fresh('control',device,world,trim=True)
    for name in ('fresh_native_a','fresh_native_b'):
        stop()
        rows[name]=run_trial(twin,twin_opt,initial['native'],rngs['native'],values,labels,
            R=R,capture=capture,restore=restore,precision=precision,amp=amp,trace=traced)
        checks[name]={k:rows[name][k] for k in ('initial_restore','rng_restore','parameters_unchanged','optimizer_unchanged',
            'inputs_unchanged','labels_unchanged')}
    bounds=dict(rtol=V.PARITY['amp_forward_rtol' if amp else 'forward_rtol'],
        atol=V.PARITY['amp_forward_atol' if amp else 'forward_atol'],
        gradient_rtol=V.PARITY['amp_gradient_rtol' if amp else 'gradient_rtol'],
        gradient_atol=V.PARITY['amp_gradient_atol' if amp else 'gradient_atol'])
    contrasts={label:compare_trials(rows[a],rows[b],**bounds) for label,a,b in [
        ('native_repeat','native_a','native_b'),('native_vs_routing','native_a','routing_a'),
        ('routing_repeat','routing_a','routing_b'),('native_vs_routing_repeat','native_b','routing_b'),
        ('native_vs_fresh_native','native_a','fresh_native_a'),('fresh_native_repeat','fresh_native_a','fresh_native_b')]}
    local_buffers={n:row['buffers'] for n,row in rows.items()}
    peers=R.gather(local_buffers,world)
    agreement={n:compare(peers[0][n],peers[-1][n]) for n in rows}
    # Record exact-gate outcomes without making them prerequisites for collection.
    for value in contrasts.values():
        value['original_final_exact_state_gate']=value['parameters']['exact'] and value['buffers']['exact']
    return dict(amp=amp,instrumentation='batchnorm_trace' if traced else 'low',initial_native_identity=initial_equal,
        restorations=checks,contrasts=contrasts,replica_buffers=agreement,
        batch_shapes=[list(x.shape) for x in values],bounds_for_description_only=bounds,
        batchnorm_modules=list(rows['native_a']['buffers']),optimizer_steps=0,
        missing_gradients={n:row['missing_gradients'] for n,row in rows.items()})
