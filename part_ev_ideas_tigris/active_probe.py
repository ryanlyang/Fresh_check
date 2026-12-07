"""Versioned Tigris modes verification embedded in the one-GH200 benchmark.

Control FP32/AMP and candidate FP32 keep strict restored-reference comparisons.
Candidate AMP uses the orthogonal operator/backward-bridge proof; legacy mixed
gradient discrepancies remain explicitly diagnostic, not relabelled as passed.
"""
import copy
import math
from pathlib import Path
from part_ev_fullscale.protocol import write_json
from part_ev_state_compare.identity import validate_post_forward_state

POLICY=dict(version='tigris_modes_active_orthogonal_v2',warmup=['reference_warmup','fast_warmup'],
    trials=['reference_a','fast_a','reference_b','fast_b'],
    comparisons=dict(reference_repeat=['reference_a','reference_b'],fast_repeat=['fast_a','fast_b'],
        reference_vs_fast=['reference_a','fast_a'],reference_vs_fast_repeat=['reference_b','fast_b']),
    global_events=4,particles=3,loss='ten_class_cross_entropy',optimizer_steps=0,retries=0,
    production_warmup=False,bounds='unchanged_PARITY',restore='full_state_rank_rng_trimmers_clear_gradients',
    execution='one_gh200_native_batchnorm_no_ddp',
    revision='explicit_admission_role_change_not_a_numerical_tolerance_change',
    unchanged_strict_cases=['control_fp32','control_amp','candidate_fp32'],
    modes_amp=dict(kind='tigris_orthogonal_amp_components_v2',particles=[3,65],
        variants=dict(A=['production',True],B=['production',False],C=['oracle',True],D=['oracle',False]),
        warmups=['A_warmup','B_warmup','C_warmup','D_warmup'],
        trials=['A_a','B_a','C_a','D_a','A_b','B_b','C_b','D_b'],
        checkpoint_pairs=dict(production=['A','B'],oracle=['C','D']),
        legacy_pairs=dict(combined_original=['A','D'],head_checkpointed=['A','C'],head_uncheckpointed=['B','D']),
        legacy_gradient_role='finite_complete_diagnostic_only_not_passed_or_waived',
        head_precisions=dict(incoming='amp',fp32='fp32',fp64='math'),
        head_warmups=['production_warmup','oracle_warmup'],
        head_trials=['production_a','oracle_a','production_b','oracle_b'],
        bridge_sources=['A','D'],bridge_backbones=['A','B'],
        bridge_warmups=['A_A_warmup','A_B_warmup','D_A_warmup','D_B_warmup'],
        bridge_trials=['A_a_A','A_a_B','D_a_A','D_a_B','A_b_A','A_b_B','D_b_A','D_b_B'],
        bridge='actual_full_CE_dz_reproduces_each_source_native_gradient_and_D_minus_A_residual',
        classifier_inputs='bitwise_equal_all_variants_and_repeats',
        optimizer_steps=0,retries=0,production_warmup=False))


def error(actual,expected,*,rtol,atol):
    import torch
    if (actual.shape!=expected.shape or actual.dtype!=expected.dtype or actual.device!=expected.device
            or not torch.isfinite(actual).all() or not torch.isfinite(expected).all()):
        raise ValueError('Malformed/nonfinite active-reference tensor')
    a,b=actual.detach().double(),expected.detach().double();difference=(a-b).abs();ratio=difference/(atol+rtol*b.abs())
    flat=int(ratio.argmax()) if ratio.numel() else 0;index=[];remaining=flat
    for size in reversed(actual.shape):index.insert(0,remaining%size);remaining//=size
    return dict(shape=list(actual.shape),dtype=str(actual.dtype),rtol=rtol,atol=atol,
        max_abs_error=float(difference.max()) if difference.numel() else 0.,
        max_tolerance_ratio=float(ratio.max()) if ratio.numel() else 0.,mismatched_elements=int((ratio>1).sum()),
        elements=actual.numel(),worst_index=index,
        actual_at_worst=float(a.flatten()[flat]) if a.numel() else 0.,
        expected_at_worst=float(b.flatten()[flat]) if b.numel() else 0.)


def validate(ctx,row,spec,arm,*,amp):
    if ctx.config.method=='modes' and arm=='candidate' and amp:
        from .component_probe import create
        return create(ctx).validate(row,spec,rank=0,world=1)
    def require(ok):
        if not ok:raise ValueError('Incomplete/out-of-bound modes active-repeat evidence')
    require(row.get('passed') is True and row.get('policy')==POLICY and row.get('amp') is amp
        and row.get('arm')==arm and row.get('initial_exact') is True)
    names=POLICY['warmup']+POLICY['trials']
    require([r.get('name') for r in row.get('trials',[])]==names)
    for trial in row['trials']:
        require(all(trial.get(k) is True for k in ('full_restore_exact','rng_restore_exact','gradients_cleared',
            'parameters_unchanged','optimizer_unchanged','inputs_unchanged')))
    require(set(row.get('comparisons',{}))==set(POLICY['comparisons']))
    parameters=spec['model_inventories'][arm];layout=row['inventory']
    require({n:m['shape'] for n,m in layout['tensors'].items() if m['role']=='parameter'}=={n:m['shape'] for n,m in parameters.items()})
    require(layout['batchnorm_running_stats'])
    shared=spec['identity_inventory']
    require(all(layout['tensors'].get(n)==m for n,m in shared['tensors'].items()))
    require(layout['batchnorm_running_stats']==shared['batchnorm_running_stats'])
    prefix='amp_' if amp else '';p=ctx.config.PARITY
    for name,pair in POLICY['comparisons'].items():
        c=row['comparisons'][name];require(c.get('trials')==pair and c.get('rng_exact') is True)
        require(set(c.get('features',{}))=={'logits','loss','z'} and set(c.get('gradients',{}))==set(parameters))
        for group,items in (('features',c['features']),('gradients',c['gradients'])):
            kind='gradient' if group=='gradients' else 'forward'
            for key,r in items.items():
                shape=parameters[key]['shape'] if group=='gradients' else {'logits':[4,10],'loss':[],'z':[4,128]}[key]
                require(r.get('shape')==shape and r.get('rtol')==p[prefix+kind+'_rtol'] and r.get('atol')==p[prefix+kind+'_atol'])
                require(r.get('dtype')=='torch.float32' if group=='gradients' or not amp else r.get('dtype') in ('torch.float16','torch.float32'))
                require(all(type(r.get(k)) in (int,float) and math.isfinite(r[k]) and r[k]>=0 for k in ('max_abs_error','max_tolerance_ratio')))
                require(r['max_tolerance_ratio']<=1 and type(r.get('mismatched_elements')) is int and r['mismatched_elements']==0
                    and type(r.get('elements')) is int and r['elements']==math.prod(shape))
        validate_post_forward_state(c['post_forward_state'],layout,ctx.config.IDENTITY_POLICY)


def run(ctx,arm,device,rank,world,*,amp=False,directory=None):
    if ctx.config.method=='modes' and arm=='candidate' and amp:
        from .component_probe import create
        return create(ctx).run(device,rank,world,directory=directory)
    import torch
    from torch.nn import functional as F
    from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
    from part_ev_screen.precision import model_precision
    from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
    from part_ev_state_compare.model import state_branches
    if ctx.config.method!='modes' or rank!=0 or world!=1:raise ValueError('One-GH200 modes-only active probe')
    R,S,V=ctx.runtime,ctx.restart,ctx.local_verification
    evidence=dict(passed=False,policy=copy.deepcopy(POLICY),amp=amp,arm=arm,trials=[],comparisons={})
    models={};starts={};handles=[];stage='initialization';observed={}
    try:
        fast,_,opt,scaler=R.fresh(arm,device,world,trim=False);R.seed_everything(84);V.activate(fast)
        reference=copy.deepcopy(fast)
        if arm=='candidate':reference.mod.fc.__class__=V.OracleHead
        models=dict(reference=reference,fast=fast);optimizer=copy.deepcopy(opt.state_dict());scale=copy.deepcopy(scaler.state_dict())
        layout=state_inventory(fast);exact_state(reference.state_dict(),fast.state_dict(),layout)
        evidence.update(initial_exact=True,inventory=layout)
        xs,y=R.tensors(R.fixed_batch(4,3),device);inputs=copy.deepcopy((xs,y))
        for owner,base in models.items():
            base.train()
            if owner=='reference':
                for branch in state_branches(base):branch.eval()
            base.zero_grad(set_to_none=True);R.seed_everything(75+rank)
            starts[owner]=(copy.deepcopy(base.state_dict()),copy.deepcopy(capture_rank_state(base)))
            handles.append(base.mod.fc.register_forward_pre_hook(lambda m,a,n=owner:observed.__setitem__(n,a[0].detach().clone())))
        def trial(name):
            owner='reference' if name.startswith('reference') else 'fast';base=models[owner];weights,rng=starts[owner]
            base.load_state_dict(weights,strict=True);base.zero_grad(set_to_none=True);restore_rank_state(base,copy.deepcopy(rng))
            exact_state(base.state_dict(),weights,layout);S.compare(capture_rank_state(base),rng,exact=True)
            if any(p.grad is not None for p in base.parameters()):raise ValueError('Uncleared active-probe gradients')
            with model_precision(base,device,training=amp):pred=base(*xs);loss=F.cross_entropy(pred.float(),y)
            loss.backward();gradients={}
            for n,p in base.named_parameters():
                if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.count_nonzero():raise ValueError('Missing/nonfinite/zero active gradient: '+n)
                if n=='mod.fc.prototypes' and not (p.grad.norm(dim=-1)>0).all():raise ValueError('Inactive prototype gradient row')
                S.compare(p,weights[n],exact=True,path=n);gradients[n]=p.grad.detach().clone()
            S.compare(opt.state_dict(),optimizer,exact=True);S.compare(scaler.state_dict(),scale,exact=True);S.compare((xs,y),inputs,exact=True)
            if base._state_pair_cache.stem is not None or base.mod.pair_embed._trimmed_mask is not None:raise ValueError('Leaked active-probe native cache')
            evidence['trials'].append(dict(name=name,full_restore_exact=True,rng_restore_exact=True,gradients_cleared=True,
                parameters_unchanged=True,optimizer_unchanged=True,inputs_unchanged=True))
            return dict(features=dict(logits=pred.detach().clone(),loss=loss.detach().clone(),z=observed[owner]),
                gradients=gradients,state=copy.deepcopy(base.state_dict()),rng=copy.deepcopy(capture_rank_state(base)))
        for name in POLICY['warmup']:stage=name;trial(name)
        rows={}
        for name in POLICY['trials']:stage=name;rows[name]=trial(name)
        prefix='amp_' if amp else '';p=ctx.config.PARITY
        for name,pair in POLICY['comparisons'].items():
            left,right=[rows[n] for n in pair];c=dict(trials=pair,features={},gradients={},rng_exact=False)
            evidence['comparisons'][name]=c
            for group in ('features','gradients'):
                kind='gradient' if group=='gradients' else 'forward'
                for key,tensor in left[group].items():
                    stage=name+'.'+group+'.'+key
                    c[group][key]=error(right[group][key],tensor,rtol=p[prefix+kind+'_rtol'],atol=p[prefix+kind+'_atol'])
            stage=name+'.state';S.compare(right['rng'],left['rng'],exact=True);c['rng_exact']=True
            c['post_forward_state']=post_forward_state(right['state'],left['state'],layout,ctx.config.IDENTITY_POLICY)
        stage='admission';evidence['passed']=True
        spec=dict(model_inventories={arm:ctx.model.inventory(fast)},identity_inventory=layout)
        validate(ctx,evidence,spec,arm,amp=amp)
        return dict(passed=True,amp=amp,gradients=len(dict(fast.named_parameters())),checkpoint_backward=True,
            dense_active_reference=True,source_gradients=True,active_repeat=evidence)
    except Exception as exc:
        evidence.update(passed=False,error=dict(stage=stage,type=type(exc).__name__,message=str(exc)))
        errors=[dict(path=n+'.'+g+'.'+key,**entry) for n,c in evidence['comparisons'].items()
            for g in ('features','gradients') for key,entry in c[g].items()]
        evidence['largest_errors']=sorted(errors,key=lambda r:r['max_tolerance_ratio'],reverse=True)[:8]
        R.log('active_reference_failure',arm=arm,amp=amp,error=evidence['error'],largest_errors=evidence['largest_errors'])
        raise
    finally:
        for h in handles:h.remove()
        for owner,base in models.items():
            if owner in starts:
                base.load_state_dict(starts[owner][0],strict=True);base.zero_grad(set_to_none=True);restore_rank_state(base,starts[owner][1])
        if directory is not None:write_json(Path(directory)/'probe.json',evidence)
