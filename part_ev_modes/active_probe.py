"""Named fixed/restored active parity in the SPORC benchmark, on both ranks.

The strict FP32/control reference uses the independent head oracle and
uncheckpointed StateMessage path. Candidate AMP delegates to the explicit v2
orthogonal component/causal bridge policy; old cross-head gradient discrepancies
remain diagnostic. No optimizer updates, retries or production warmup are added.
"""
import copy
import math
from pathlib import Path
from .config import ACTIVE_PROBE_POLICY as POLICY,IDENTITY_POLICY,PARITY
from part_ev_fullscale.protocol import write_json
from part_ev_state_compare.identity import validate_post_forward_state


def error(actual,expected,*,rtol,atol):
    import torch
    if (actual.shape!=expected.shape or actual.dtype!=expected.dtype or actual.device!=expected.device
            or not actual.is_floating_point() or not torch.isfinite(actual).all() or not torch.isfinite(expected).all()):
        raise ValueError('Malformed/nonfinite active-reference tensor')
    a,b=actual.detach().double(),expected.detach().double()
    difference=(a-b).abs();ratio=difference/(atol+rtol*b.abs())
    flat=int(ratio.argmax()) if ratio.numel() else 0;index=[];remaining=flat
    for size in reversed(actual.shape):index.insert(0,remaining%size);remaining//=size
    return dict(shape=list(actual.shape),dtype=str(actual.dtype),rtol=rtol,atol=atol,
        max_abs_error=float(difference.max()) if difference.numel() else 0.,
        max_tolerance_ratio=float(ratio.max()) if ratio.numel() else 0.,mismatched_elements=int((ratio>1).sum()),
        elements=actual.numel(),worst_index=index,
        actual_at_worst=float(a.flatten()[flat]) if a.numel() else 0.,
        expected_at_worst=float(b.flatten()[flat]) if b.numel() else 0.)


def validate(row,spec,arm,*,amp,rank,world=2):
    """Recheck named coverage, producer types, original bounds, restores and BN."""
    if arm=='modes' and amp:
        from .component_probe import validate as validate_components
        return validate_components(row,spec,rank=rank,world=world)
    def require(ok):
        if not ok:raise ValueError('Incomplete/out-of-bound SPORC modes active-repeat evidence')
    require(world in (1,2) and type(rank) is int and 0<=rank<world)
    require(row.get('passed') is True and row.get('policy')==POLICY==spec.get('active_probe_policy')
        and row.get('amp') is amp and row.get('arm')==arm and row.get('rank')==rank
        and row.get('world_size')==world and row.get('local_events')==POLICY['global_events']//world
        and row.get('initial_exact') is True)
    require([r.get('name') for r in row.get('trials',[])]==POLICY['warmup']+POLICY['trials'])
    for trial in row['trials']:
        require(all(trial.get(k) is True for k in ('full_restore_exact','rng_restore_exact','gradients_cleared',
            'parameters_unchanged','optimizer_unchanged','scaler_unchanged','inputs_unchanged')))
    parameters=spec['model_inventories'][arm];layout=row['inventory'];shared=spec['identity_inventory']
    require({n:m['shape'] for n,m in layout['tensors'].items() if m['role']=='parameter'}==
        {n:m['shape'] for n,m in parameters.items()})
    require(layout['batchnorm_running_stats'] and layout['batchnorm_running_stats']==shared['batchnorm_running_stats'])
    require(all(layout['tensors'].get(n)==m for n,m in shared['tensors'].items()))
    require(set(row.get('comparisons',{}))==set(POLICY['comparisons']))
    prefix='amp_' if amp else ''
    for name,pair in POLICY['comparisons'].items():
        c=row['comparisons'][name];require(c.get('trials')==pair and c.get('rng_exact') is True)
        require(set(c.get('features',{}))=={'logits','loss','z'} and set(c.get('gradients',{}))==set(parameters))
        for group,items in (('features',c['features']),('gradients',c['gradients'])):
            kind='gradient' if group=='gradients' else 'forward'
            for key,r in items.items():
                shape=parameters[key]['shape'] if group=='gradients' else {
                    'logits':[POLICY['global_events']//world,10],'loss':[],
                    'z':[POLICY['global_events']//world,128]}[key]
                require(r.get('shape')==shape and r.get('rtol')==PARITY[prefix+kind+'_rtol']
                    and r.get('atol')==PARITY[prefix+kind+'_atol'])
                dtype='torch.float32' if group=='gradients' or not amp or key=='loss' or (key=='logits' and arm=='modes') else None
                require(r.get('dtype')==dtype if dtype else r.get('dtype') in ('torch.float16','torch.float32'))
                require(all(type(r.get(k)) in (int,float) and math.isfinite(r[k]) and r[k]>=0
                    for k in ('max_abs_error','max_tolerance_ratio')))
                require(r['max_tolerance_ratio']<=1 and type(r.get('mismatched_elements')) is int
                    and r['mismatched_elements']==0 and type(r.get('elements')) is int
                    and r['elements']==math.prod(shape))
                require(isinstance(r.get('worst_index'),list) and len(r['worst_index'])==len(shape)
                    and all(type(i) is int and 0<=i<n for i,n in zip(r['worst_index'],shape)))
                require(all(type(r.get(k)) in (int,float) and math.isfinite(r[k])
                    for k in ('actual_at_worst','expected_at_worst')))
        validate_post_forward_state(c['post_forward_state'],layout,IDENTITY_POLICY)


def run(arm,device,rank,world,*,amp=False,directory=None):
    if arm=='modes' and amp:
        from .component_probe import run as run_components
        return run_components(device,rank,world,directory=directory)
    import torch
    from torch.nn import functional as F
    from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
    from part_ev_screen.precision import model_precision
    from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
    from part_ev_state_compare.model import state_branches
    from . import runtime as R,restart as S,verification as V
    from .model import inventory
    if arm not in ('control','modes') or world not in (1,2) or not 0<=rank<world:
        raise ValueError('SPORC modes active-probe arm/rank contract')
    evidence=dict(passed=False,policy=copy.deepcopy(POLICY),amp=amp,arm=arm,rank=rank,
        world_size=world,local_events=POLICY['global_events']//world,trials=[],comparisons={})
    models={};starts={};handles=[];stage='initialization';observed={}
    try:
        # Actual two-rank SyncBN but deliberately no DDP wrapper/reducer:
        # the separate distributed gate checks reduction. Use the existing
        # runtime's explicit integration-probe construction for local gradients.
        fast,_,opt,scaler=R.fresh(arm,device,1,trim=False,training_world=2 if world==2 else None)
        R.seed_everything(84);V.activate(fast)
        reference=copy.deepcopy(fast)
        if arm=='modes':reference.mod.fc.__class__=V.OracleHead
        models=dict(reference=reference,fast=fast)
        optimizer=copy.deepcopy(opt.state_dict());scale=copy.deepcopy(scaler.state_dict())
        layout=state_inventory(fast);exact_state(reference.state_dict(),fast.state_dict(),layout)
        evidence.update(initial_exact=True,inventory=layout)
        xs,y=R.tensors(R.split_batch(R.fixed_batch(4,3),rank,world),device);inputs=copy.deepcopy((xs,y))
        for owner,base in models.items():
            base.train()
            if owner=='reference':
                for branch in state_branches(base):branch.eval()
            base.zero_grad(set_to_none=True);R.seed_everything(75+rank)
            starts[owner]=(copy.deepcopy(base.state_dict()),copy.deepcopy(capture_rank_state(base)))
            handles.append(base.mod.fc.register_forward_pre_hook(lambda m,a,n=owner:observed.__setitem__(n,a[0].detach().clone())))
        def trial(name):
            owner='reference' if name.startswith('reference') else 'fast'
            base=models[owner];weights,rng=starts[owner]
            def restore():
                base.load_state_dict(weights,strict=True);base.zero_grad(set_to_none=True)
                restore_rank_state(base,copy.deepcopy(rng))
                exact_state(base.state_dict(),weights,layout);S.compare(capture_rank_state(base),rng,exact=True)
                if any(p.grad is not None for p in base.parameters()):raise ValueError('Uncleared active-probe gradients')
            # Coordinate local validation before the next SyncBN collective;
            # a fault on one rank must not strand the peer in a later trial.
            R.all_call(restore,world)
            with model_precision(base,device,training=amp):pred=base(*xs);loss=F.cross_entropy(pred.float(),y)
            loss.backward()
            def inspect():
                gradients={}
                for n,p in base.named_parameters():
                    if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.count_nonzero():
                        raise ValueError('Missing/nonfinite/zero active gradient: '+n)
                    if n=='mod.fc.prototypes' and not (p.grad.norm(dim=-1)>0).all():
                        raise ValueError('Inactive prototype gradient row')
                    S.compare(p,weights[n],exact=True,path=n);gradients[n]=p.grad.detach().clone()
                S.compare(opt.state_dict(),optimizer,exact=True);S.compare(scaler.state_dict(),scale,exact=True)
                S.compare((xs,y),inputs,exact=True)
                if base._state_pair_cache.stem is not None or base.mod.pair_embed._trimmed_mask is not None:
                    raise ValueError('Leaked active-probe native cache')
                evidence['trials'].append(dict(name=name,full_restore_exact=True,rng_restore_exact=True,
                    gradients_cleared=True,parameters_unchanged=True,optimizer_unchanged=True,
                    scaler_unchanged=True,inputs_unchanged=True))
                return dict(features=dict(logits=pred.detach().clone(),loss=loss.detach().clone(),z=observed[owner]),
                    gradients=gradients,state=copy.deepcopy(base.state_dict()),rng=copy.deepcopy(capture_rank_state(base)))
            return R.all_call(inspect,world)
        for name in POLICY['warmup']:stage=name;trial(name)
        rows={}
        for name in POLICY['trials']:stage=name;rows[name]=trial(name)
        prefix='amp_' if amp else ''
        for name,pair in POLICY['comparisons'].items():
            left,right=[rows[n] for n in pair];c=dict(trials=pair,features={},gradients={},rng_exact=False)
            evidence['comparisons'][name]=c
            for group in ('features','gradients'):
                kind='gradient' if group=='gradients' else 'forward'
                for key,tensor in left[group].items():
                    stage=name+'.'+group+'.'+key
                    c[group][key]=error(right[group][key],tensor,
                        rtol=PARITY[prefix+kind+'_rtol'],atol=PARITY[prefix+kind+'_atol'])
            stage=name+'.state';S.compare(right['rng'],left['rng'],exact=True);c['rng_exact']=True
            c['post_forward_state']=post_forward_state(right['state'],left['state'],layout,IDENTITY_POLICY)
        stage='admission';evidence['passed']=True
        validate(evidence,dict(model_inventories={arm:inventory(fast)},identity_inventory=layout,
            active_probe_policy=POLICY),arm,amp=amp,rank=rank,world=world)
        return dict(passed=True,amp=amp,gradients=len(dict(fast.named_parameters())),checkpoint_backward=True,
            dense_active_reference=True,source_gradients=True,active_repeat=evidence)
    except Exception as exc:
        evidence.update(passed=False,error=dict(stage=stage,type=type(exc).__name__,message=str(exc)))
        errors=[dict(path=n+'.'+g+'.'+key,**entry) for n,c in evidence['comparisons'].items()
            for g in ('features','gradients') for key,entry in c[g].items()]
        evidence['largest_errors']=sorted(errors,key=lambda r:r['max_tolerance_ratio'],reverse=True)[:8]
        R.log('active_reference_failure',arm=arm,rank=rank,amp=amp,error=evidence['error'],largest_errors=evidence['largest_errors'])
        raise
    finally:
        for h in handles:h.remove()
        for owner,base in models.items():
            if owner in starts:
                base.load_state_dict(starts[owner][0],strict=True);base.zero_grad(set_to_none=True)
                restore_rank_state(base,starts[owner][1])
        if directory is not None:write_json(Path(directory)/f'probe_rank_{rank}.json',evidence)
