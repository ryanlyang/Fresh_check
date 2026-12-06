"""Four-way CE, head-only derivatives, and identical-upstream backbone replay."""
import copy
from contextlib import contextmanager
import torch
from .protocol import POLICY

VARIANTS=POLICY['variants']
PAIRS=dict(checkpoint_production=['A','B'],checkpoint_oracle=['C','D'],
    head_checkpointed=['A','C'],head_uncheckpointed=['B','D'],combined_original=['A','D'])


def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {n:cpu(v) for n,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(cpu(v) for v in value)
    return copy.deepcopy(value)


def error(actual,expected,*,rtol,atol):
    comparable=(isinstance(actual,torch.Tensor) and isinstance(expected,torch.Tensor)
        and actual.shape==expected.shape and actual.dtype==expected.dtype)
    row=dict(comparable=comparable,actual_shape=list(actual.shape) if isinstance(actual,torch.Tensor) else None,
        expected_shape=list(expected.shape) if isinstance(expected,torch.Tensor) else None,
        actual_dtype=str(actual.dtype) if isinstance(actual,torch.Tensor) else None,
        expected_dtype=str(expected.dtype) if isinstance(expected,torch.Tensor) else None,
        rtol=rtol,atol=atol,finite=False,exact=False,within_bounds=False,
        max_abs_error=None,max_tolerance_ratio=None,mismatched_elements=None,worst_index=None)
    if not comparable:return row
    row['finite']=bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    if not row['finite']:return row
    a,b=actual.double(),expected.double();difference=(a-b).abs();ratio=difference/(atol+rtol*b.abs())
    flat=int(ratio.argmax()) if ratio.numel() else 0;remaining=flat;index=[]
    for size in reversed(actual.shape):index.insert(0,remaining%size);remaining//=size
    row.update(exact=torch.equal(actual,expected),max_abs_error=float(difference.max()) if difference.numel() else 0.,
        max_tolerance_ratio=float(ratio.max()) if ratio.numel() else 0.,
        mismatched_elements=int((ratio>1).sum()),worst_index=index)
    row['within_bounds']=row['max_tolerance_ratio']<=1
    return row


def named(actual,expected,*,rtol,atol):
    values={n:error(actual.get(n),expected.get(n),rtol=rtol,atol=atol) for n in sorted(set(actual)|set(expected))}
    return dict(complete_keys=set(actual)==set(expected),within_bounds=bool(values)
        and set(actual)==set(expected) and all(r['within_bounds'] for r in values.values()),tensors=values)


def bounds(V,amp,kind):
    prefix='amp_' if amp else ''
    return dict(rtol=V.PARITY[prefix+kind+'_rtol'],atol=V.PARITY[prefix+kind+'_atol'])


def largest(comparison,count=5):
    rows=[dict(group=group,path=n,**e) for group,r in comparison.items() if isinstance(r,dict)
        for n,e in r.get('tensors',{}).items()]
    return sorted(rows,key=lambda r:float('inf') if r['max_tolerance_ratio'] is None else r['max_tolerance_ratio'],reverse=True)[:count]


def contrast(R,S,V,actual,expected,*,amp):
    row=dict(features=named(actual['features'],expected['features'],**bounds(V,amp,'forward')),
        gradients=named(actual['gradients'],expected['gradients'],**bounds(V,amp,'gradient')))
    try:S.compare(actual['rng'],expected['rng'],exact=True);row['rng_exact']=True
    except ValueError:row['rng_exact']=False
    # Only registered BN running stats are bounded, using the existing FP32
    # forward bounds even in AMP. Every other post-forward state stays exact.
    stats=set(expected['bn_stats'])
    row['buffers']=named({n:v for n,v in actual['buffers'].items() if n in stats},
        {n:v for n,v in expected['buffers'].items() if n in stats},**bounds(V,False,'forward'))
    try:
        if actual['bn_stats']!=expected['bn_stats']:raise ValueError('BN registration changed')
        S.compare({n:v for n,v in actual['buffers'].items() if n not in stats},
            {n:v for n,v in expected['buffers'].items() if n not in stats},exact=True)
        row['other_buffers_exact']=True
    except ValueError:row['other_buffers_exact']=False
    order=list(expected['features'])
    row['first_out_of_bound_feature']=next((n for n in order if not row['features']['tensors'][n]['within_bounds']),None)
    row['largest_errors']=largest(row)
    return row


@contextmanager
def observe(base,*,traced=False):
    """Low mode mirrors the failed hook; tracing adds activation retention."""
    features={};counts={};handles=[];z={}
    modules=[]
    if traced:
        modules=[('embedding',base.mod.embed),('pair_bias',base.mod.pair_embed)]
        modules += [(f'H{i+1}',m) for i,m in enumerate(base.mod.blocks)]
        modules += [(f'class_{i}',m) for i,m in enumerate(base.mod.cls_blocks)]
    def capture(name,value):
        counts[name]=counts.get(name,0)+1;features[name]=value.detach()
    try:
        for name,module in modules:
            handles.append(module.register_forward_hook(lambda m,a,out,n=name:capture(n,out)))
        def classifier_input(m,args):
            value=args[0];value.retain_grad();z['value']=value;capture('z',value)
        handles.append(base.mod.fc.register_forward_pre_hook(classifier_input))
        yield features,counts,z
    finally:
        for handle in handles:handle.remove()


def experiment(R,V,S,device,rank,world,*,capture,restore,precision,particles=3,amp=False,traced=False,stop=lambda:None):
    from part_ev_state_compare.model import state_branches
    from part_ev_modes import oracles
    from torch.nn import functional as F
    stop()
    base,_,opt,scaler=R.fresh('modes',device,1,trim=False,training_world=2 if world==2 else None)
    R.seed_everything(84);V.activate(base)
    models={label:base if label=='A' else copy.deepcopy(base) for label in VARIANTS}
    initials={};rngs={};variant_metadata={};initial=cpu(base.state_dict())
    opt_before=cpu(opt.state_dict());scale_before=cpu(scaler.state_dict())
    for label,model in models.items():
        kind,checkpointed=VARIANTS[label]
        if kind=='oracle':model.mod.fc.__class__=V.OracleHead
        model.train()
        if not checkpointed:
            for branch in state_branches(model):branch.eval()
        if any(not m.training for m in model.modules() if isinstance(m,(torch.nn.modules.batchnorm._BatchNorm,torch.nn.Dropout))):
            raise ValueError('Isolation changed native BatchNorm/dropout training mode')
        S.compare(cpu(model.state_dict()),initial,exact=True)
        R.seed_everything(75+rank);initials[label]=cpu(model.state_dict());rngs[label]=cpu(capture(model))
        branches=list(state_branches(model))
        variant_metadata[label]=dict(head_class=type(model.mod.fc).__name__,
            checkpointed_branches=sum(b.training for b in branches),state_branches=len(branches),
            query_chunks=[getattr(b,'chunk_size',None) for b in branches],
            native_bn_and_dropout_training=True,
            syncbn_modules=sum(isinstance(m,torch.nn.SyncBatchNorm) for m in model.modules()))
    xs,y=R.tensors(R.split_batch(R.fixed_batch(4,particles),rank,world),device);inputs=cpu((xs,y))
    restorations=[]
    def reset(label):
        stop();model=models[label]
        def action():
            model.load_state_dict(initials[label],strict=True);model.zero_grad(set_to_none=True)
            restore(model,cpu(rngs[label]));S.compare(cpu(model.state_dict()),initials[label],exact=True)
            S.compare(capture(model),rngs[label],exact=True)
            if any(p.grad is not None for p in model.parameters()):raise ValueError('Isolation gradients not cleared')
        R.all_call(action,world)
        return model
    def trial(label,*,upstream=None):
        model=reset(label)
        with observe(model,traced=traced) as (features,counts,z),precision(model,device,training=amp):
            logits=model(*xs);loss=F.cross_entropy(logits.float(),y)
        if upstream is None:loss.backward()
        else:
            incoming=upstream.to(device)
            def verify_upstream():
                if incoming.shape!=z['value'].shape or incoming.dtype!=z['value'].dtype:
                    raise ValueError('Common upstream gradient shape/dtype changed')
                S.compare(cpu(incoming),upstream,exact=True)
            R.all_call(verify_upstream,world)
            torch.autograd.backward(z['value'],incoming)
        def inspect():
            expected={'z'}
            if traced:expected|={'embedding','pair_bias',*{f'H{i+1}' for i in range(8)},*{f'class_{i}' for i in range(2)}}
            if set(counts)!=expected or any(n!=1 for n in counts.values()):
                raise ValueError('Isolation native forward coverage changed')
            S.compare(cpu(dict(model.named_parameters())),{n:initials[label][n] for n,_ in model.named_parameters()},exact=True)
            S.compare(opt.state_dict(),opt_before,exact=True);S.compare(scaler.state_dict(),scale_before,exact=True)
            S.compare(cpu((xs,y)),inputs,exact=True)
            if model._state_pair_cache.stem is not None or model.mod.pair_embed._trimmed_mask is not None:
                raise ValueError('Isolation native cache leaked')
            gradients={n:cpu(p.grad) for n,p in model.named_parameters() if upstream is None or not n.startswith('mod.fc.')}
            if any(g is None for g in gradients.values()) or z['value'].grad is None:
                raise ValueError('Isolation disconnected a required source gradient')
            if upstream is not None:S.compare(cpu(z['value'].grad),upstream,exact=True)
            features['logits']=logits.detach();features['loss']=loss.detach()
            restorations.append(dict(variant=label,kind='ce' if upstream is None else 'common_gradient',
                exact_state=True,exact_rng=True,gradients_cleared=True,parameters_unchanged=True,
                optimizer_unchanged=True,scaler_unchanged=True,inputs_unchanged=True))
            stats=sorted(prefix+'.'+key if prefix else key for prefix,m in model.named_modules()
                if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)
                for key in ('running_mean','running_var') if getattr(m,key) is not None)
            return dict(features=cpu(features),gradients=gradients,z=cpu(z['value']),dz=cpu(z['value'].grad),bn_stats=stats,
                buffers=cpu(dict(model.named_buffers())),rng=cpu(capture(model)))
        return R.all_call(inspect,world)
    try:
        # Fixed warmup and two repeats for every variant, never best-of retries.
        for label in VARIANTS:trial(label)
        rows={label:[trial(label),trial(label)] for label in VARIANTS}
        matrix={}
        for name,(left,right) in PAIRS.items():
            matrix[name]=[contrast(R,S,V,rows[right][i],rows[left][i],amp=amp) for i in (0,1)]
        repeats={label:contrast(R,S,V,values[1],values[0],amp=amp) for label,values in rows.items()}
        common=rows['A'][0];head_results={}
        for mode in ('incoming','fp32','fp64'):
            stop();dtype=common['z'].dtype if mode=='incoming' else torch.float32 if mode=='fp32' else torch.float64
            def head_trial(kind):
                before=cpu(capture(base))
                head=copy.deepcopy(models['A'].mod.fc).to(device=device,dtype=torch.float64 if mode=='fp64' else torch.float32)
                head.zero_grad(set_to_none=True);z=common['z'].to(device=device,dtype=dtype).detach().requires_grad_(True)
                start=cpu(head.state_dict());input_before=cpu(z)
                if kind=='oracle':
                    if mode=='fp64':
                        # Supplemental double oracle: the actual adapter is
                        # deliberately FP32-only and must not be rewritten.
                        with torch.autocast(device.type,enabled=False):
                            pred=oracles.logits(z,head.prototypes,head.class_bias,head.raw_scale)
                    else:
                        head.__class__=V.OracleHead;pred=head(z)
                else:pred=head(z)
                loss=F.cross_entropy(pred,y);loss.backward()
                S.compare(head.state_dict(),start,exact=True);S.compare(cpu(z),input_before,exact=True)
                S.compare(capture(base),before,exact=True)
                return dict(features=cpu(dict(logits=pred,loss=loss)),
                    gradients=cpu(dict(z=z.grad,**{n:p.grad for n,p in head.named_parameters()})))
            # FP64 supplemental evidence uses the existing math-oracle bounds;
            # incoming/native-head proofs retain their existing forward/gradient bounds.
            forward=gradient=dict(rtol=V.PARITY['math_rtol'],atol=V.PARITY['math_atol']) if mode=='fp64' else None
            def head_compare(actual,expected):
                comparison=dict(features=named(actual['features'],expected['features'],**(forward or bounds(V,amp,'forward'))),
                    gradients=named(actual['gradients'],expected['gradients'],**(gradient or bounds(V,amp,'gradient'))))
                comparison['largest_errors']=largest(comparison);return comparison
            def coordinated_head(kind):return R.all_call(lambda:head_trial(kind),world)
            for kind in ('production','oracle'):coordinated_head(kind)
            records={kind:[coordinated_head(kind),coordinated_head(kind)] for kind in ('production','oracle')}
            head_results[mode]=dict(head_compare(records['oracle'][0],records['production'][0]),
                input_dtype=str(dtype),head_dtype='torch.float64' if mode=='fp64' else 'torch.float32',
                warmups_per_head=1,measured_repeats=2,parameters_inputs_rng_unchanged=True,
                repeat_comparison=head_compare(records['oracle'][1],records['production'][1]),
                repeats={kind:head_compare(values[1],values[0]) for kind,values in records.items()})
            head_results[mode]['largest_errors']=largest(head_results[mode])
        upstream=common['dz']
        replay={label:[trial(label,upstream=upstream),trial(label,upstream=upstream)] for label in ('A','B')}
        common_gradient=dict(source='A_first_measured_CE',dtype=str(upstream.dtype),shape=list(upstream.shape),
            upstream_exact=True,comparisons=[contrast(R,S,V,replay['B'][i],replay['A'][i],amp=amp) for i in (0,1)],
            repeats={label:contrast(R,S,V,r[1],r[0],amp=amp) for label,r in replay.items()})
        return dict(complete=True,rank=rank,world_size=world,amp=amp,particles=particles,traced=traced,local_events=len(y),
            original_parity=copy.deepcopy(V.PARITY),variants=copy.deepcopy(VARIANTS),matrix=matrix,repeats=repeats,
            variant_metadata=variant_metadata,
            head_only=head_results,common_gradient=common_gradient,restorations=restorations,
            optimizer_steps=0,authorizes_training=False,authorizes_benchmark_retry=False,changes_tolerances=False)
    finally:
        for label,model in models.items():
            model.load_state_dict(initials[label],strict=True);model.zero_grad(set_to_none=True)
        restore(base,rngs['A'])


def concise(row):
    def summary(c):
        return dict(features_within_bounds=c['features']['within_bounds'],
            gradients_within_bounds=c['gradients']['within_bounds'],rng_exact=c.get('rng_exact'),
            bn_within_bounds=c.get('buffers',{}).get('within_bounds'),other_buffers_exact=c.get('other_buffers_exact'),
            first_out_of_bound_feature=c.get('first_out_of_bound_feature'),largest_errors=c['largest_errors'][:3])
    return dict(rank=row['rank'],amp=row['amp'],particles=row['particles'],traced=row['traced'],complete=row['complete'],
        matrix={n:[summary(c) for c in comparisons] for n,comparisons in row['matrix'].items()},
        repeats={n:summary(c) for n,c in row['repeats'].items()},
        head_only={n:dict(summary(c),repeat_comparison=summary(c['repeat_comparison']),
            repeats={k:summary(v) for k,v in c['repeats'].items()}) for n,c in row['head_only'].items()},
        common_gradient=[summary(c) for c in row['common_gradient']['comparisons']])
