"""Fixed disposable native-repeat probe; no production math or tolerance edits."""
import copy
import math
from pathlib import Path
from .config import PARITY,IDENTITY_POLICY,IDENTITY_PROBE_POLICY
from part_ev_state_compare.identity import validate_post_forward_state

FEATURES=('logits','loss',*[f'particle_{i}' for i in range(8)])


def tensor_error(actual,expected,*,rtol,atol):
    import torch
    if (actual.shape!=expected.shape or actual.dtype!=expected.dtype or actual.device!=expected.device
            or not actual.is_floating_point() or not torch.isfinite(actual).all() or not torch.isfinite(expected).all()):
        raise ValueError('Malformed/nonfinite native identity tensor')
    difference=(actual.detach().double()-expected.detach().double()).abs()
    ratio=difference/(atol+rtol*expected.detach().double().abs())
    return dict(shape=list(actual.shape),dtype=str(actual.dtype),exact=torch.equal(actual,expected),
        max_abs_error=float(difference.max()) if difference.numel() else 0.,
        max_tolerance_ratio=float(ratio.max()) if ratio.numel() else 0.,
        mismatched_elements=int((ratio>1).sum()),elements=actual.numel(),rtol=rtol,atol=atol)


def _error(row,shape,dtypes,*,rtol,atol):
    if (row.get('shape')!=shape or row.get('dtype') not in dtypes or type(row.get('exact')) is not bool
            or row.get('rtol')!=rtol or row.get('atol')!=atol
            or any(type(row.get(k)) not in (int,float) or not math.isfinite(row[k]) or row[k]<0
                for k in ('max_abs_error','max_tolerance_ratio'))
            or row['max_tolerance_ratio']>1 or type(row.get('mismatched_elements')) is not int or row['mismatched_elements']!=0
            or type(row.get('elements')) is not int or row['elements']!=math.prod(shape)
            or row['exact']!=(row['max_abs_error']==0)
            or (row['max_abs_error']==0)!=(row['max_tolerance_ratio']==0)):
        raise ValueError('Native identity tensor bound or coverage changed')


def validate(spec,row,*,amp):
    """Recheck EVERY comparison against frozen bounds and prepared registration."""
    if (row.get('passed') is not True or row.get('amp') is not amp
            or row.get('policy')!=IDENTITY_PROBE_POLICY or row.get('initial_exact') is not True
            or any(type(row.get(k)) is not int or row[k]!=v
                for k,v in (('optimizer_steps',0),('retries',0),('warmups_per_model',1)))
            or row.get('full_restores_exact') is not True or row.get('gradients_cleared') is not True
            or row.get('identity_inventory')!=spec['identity_inventory']
            or set(row.get('comparisons',{}))!=set(IDENTITY_PROBE_POLICY['comparisons'])):
        raise ValueError('Incomplete fixed native-repeat identity evidence')
    names=IDENTITY_PROBE_POLICY['warmup_trials']+IDENTITY_PROBE_POLICY['measured_trials']
    trials=row.get('trials',[])
    if [r.get('name') for r in trials]!=names:raise ValueError('Native identity trial order/coverage changed')
    pipeline={'trimmer','embedding','pairs','classifier','class_0','class_1',*[f'particle_{i}' for i in range(8)]}
    for trial in trials:
        if (trial.get('calls')!={n:1 for n in pipeline}
                or any(trial.get(k) is not True for k in ('exact_restore','rng_restore_exact','parameters_unchanged','gradients_cleared'))):
            raise ValueError('Native identity restore/parameter/call evidence changed')
    inventory=spec['identity_inventory'];gradients={n:m for n,m in inventory['tensors'].items() if m['role']=='parameter'}
    prefix='amp_' if amp else '';fwd={k:PARITY[prefix+'forward_'+k] for k in ('rtol','atol')}
    grad={k:PARITY[prefix+'gradient_'+k] for k in ('rtol','atol')}
    for label,names in IDENTITY_PROBE_POLICY['comparisons'].items():
        comparison=row['comparisons'][label]
        if (comparison.get('trials')!=names or comparison.get('rng_exact') is not True
                or set(comparison.get('features',{}))!=set(FEATURES) or set(comparison.get('gradients',{}))!=set(gradients)):
            raise ValueError('Missing native/candidate feature, gradient or RNG comparison')
        for name in FEATURES:
            shape=[8,10] if name=='logits' else [] if name=='loss' else [9,8,128]
            _error(comparison['features'][name],shape,('torch.float32','torch.float16') if amp else ('torch.float32',),**fwd)
        for name,metadata in gradients.items():_error(comparison['gradients'][name],metadata['shape'],(metadata['dtype'],),**grad)
        validate_post_forward_state(comparison['post_forward_state'],inventory,IDENTITY_POLICY)


def run(device,rank=0,world=1,*,amp=False,directory=None):
    import torch
    from torch.nn import functional as F
    from . import runtime as R
    from .verification import activate
    from .observations import NATIVE
    from .restart import compare,cpu_copy
    from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
    from part_ev_fullscale.protocol import write_json
    from part_ev_screen.precision import model_precision
    from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
    if rank!=0 or world!=1:raise ValueError('This embedded probe requires the one-GH200 native-BN contract')
    evidence=dict(passed=False,amp=amp,policy=copy.deepcopy(IDENTITY_PROBE_POLICY),trials=[],comparisons={},
        optimizer_steps=0,retries=0,warmups_per_model=1);handles=[];stage='initialization'
    owners={};starts={};counts={};features={}
    try:
        native,_,_,_=R.fresh('control',device,world,trim=False);initial=capture_rank_state(native)
        candidate,_,_,_=R.fresh('transport',device,world,trim=False)
        compare(capture_rank_state(candidate),initial,exact=True)
        layout=state_inventory(native);keys=set(layout['tensors'])
        shared=lambda base:{n:t for n,t in base.state_dict().items() if n in keys}
        if state_inventory(candidate,keys)!=layout:raise ValueError('Shared native registration changed')
        exact_state(shared(candidate),shared(native),layout)
        activate(native);state=candidate.state_dict();state.update(native.state_dict());candidate.load_state_dict(state,strict=True)
        exact_state(shared(candidate),shared(native),layout)
        evidence.update(initial_exact=True,identity_inventory=layout)
        values,y=R.tensors(R.fixed_batch(8,9),device);owners={'native':native,'candidate':candidate}
        def pipeline(base):
            return {'trimmer':base.mod.trimmer,'embedding':base.mod.embed,'pairs':base.mod.pair_embed,
                'classifier':base.mod.fc,**{f'particle_{i}':b for i,b in enumerate(base.mod.blocks)},
                **{f'class_{i}':b for i,b in enumerate(base.mod.cls_blocks)}}
        for owner,base in owners.items():
            base.train();base.zero_grad(set_to_none=True);R.seed_everything(608)
            starts[owner]=(cpu_copy(base.state_dict()),cpu_copy(capture_rank_state(base)),state_inventory(base))
            for key,module in pipeline(base).items():
                def observe(_m,_a,out,owner=owner,key=key):
                    counts[owner][key]=counts[owner].get(key,0)+1
                    if key.startswith('particle_'):features[owner][key]=out.detach().clone()
                handles.append(module.register_forward_hook(observe))
        def trial(name):
            owner='native' if name.startswith('native') else 'candidate';base=owners[owner]
            weights,rng,inventory=starts[owner]
            base.load_state_dict(weights,strict=True);base.zero_grad(set_to_none=True);restore_rank_state(base,rng)
            exact_state(base.state_dict(),weights,inventory);compare(capture_rank_state(base),rng,exact=True)
            if any(p.grad is not None for p in base.parameters()):raise ValueError('Probe gradients not cleared')
            counts[owner]={};features[owner]={};token=NATIVE.set(owner=='candidate')
            try:
                with model_precision(base,device,training=amp):logits=base(*values);loss=F.cross_entropy(logits,y)
                loss.backward()
            finally:NATIVE.reset(token)
            if counts[owner]!={n:1 for n in pipeline(base)}:raise ValueError('Native pipeline call coverage changed')
            if not R.finite_state(base.state_dict()):raise ValueError('Nonfinite identity model state')
            for n,p in base.named_parameters():compare(p,weights[n],exact=True,path=n)
            grads={n:p.grad.detach().clone() for n,p in base.named_parameters() if n in keys and p.grad is not None}
            if set(grads)!=set(dict(native.named_parameters())) or not R.finite_state(grads):raise ValueError('Missing/nonfinite native gradient')
            features[owner].update(logits=logits.detach().clone(),loss=loss.detach().clone())
            evidence['trials'].append(dict(name=name,calls=dict(counts[owner]),exact_restore=True,
                rng_restore_exact=True,parameters_unchanged=True,gradients_cleared=True))
            return dict(features=dict(features[owner]),gradients=grads,state=cpu_copy(shared(base)),rng=capture_rank_state(base))
        for name in IDENTITY_PROBE_POLICY['warmup_trials']:stage=name;trial(name)
        rows={}
        for name in IDENTITY_PROBE_POLICY['measured_trials']:stage=name;rows[name]=trial(name)
        evidence.update(full_restores_exact=True,gradients_cleared=True)
        prefix='amp_' if amp else '';fwd={k:PARITY[prefix+'forward_'+k] for k in ('rtol','atol')}
        grad={k:PARITY[prefix+'gradient_'+k] for k in ('rtol','atol')}
        for label,names in IDENTITY_PROBE_POLICY['comparisons'].items():
            stage=label;left,right=[rows[n] for n in names]
            comparison=dict(trials=names,features={},gradients={},rng_exact=False)
            evidence['comparisons'][label]=comparison
            for name in FEATURES:
                stage=label+'.features.'+name
                comparison['features'][name]=tensor_error(right['features'][name],left['features'][name],**fwd)
            for name,g in left['gradients'].items():
                stage=label+'.gradients.'+name
                comparison['gradients'][name]=tensor_error(right['gradients'][name],g,**grad)
            stage=label+'.state'
            compare(right['rng'],left['rng'],exact=True);comparison['rng_exact']=True
            comparison['post_forward_state']=post_forward_state(right['state'],left['state'],layout,IDENTITY_POLICY)
        stage='admission';evidence['passed']=True
        validate({'identity_inventory':layout},evidence,amp=amp)
        result=dict(passed=True,amp=amp,native_pipeline=evidence['trials'][3]['calls'],rng_exact=True,
            base_state_initial_exact=True,nonzero_state=True,forced_native_only=True,block_outputs=list(range(8)),
            backbone_gradients=len(dict(native.named_parameters())),native_repeat=evidence)
        return result
    except Exception as exc:
        evidence.update(passed=False,error=dict(stage=stage,type=type(exc).__name__,message=str(exc)))
        worst=[]
        for label,comparison in evidence['comparisons'].items():
            for group in ('features','gradients'):
                for name,entry in comparison.get(group,{}).items():
                    worst.append(dict(path=label+'.'+group+'.'+name,**entry))
        evidence['largest_errors']=sorted(worst,key=lambda r:r['max_tolerance_ratio'],reverse=True)[:8]
        R.log('initial_identity_failure',amp=amp,error=evidence['error'],largest_errors=evidence['largest_errors'])
        raise
    finally:
        for handle in handles:handle.remove()
        for owner,base in owners.items():
            if owner in starts:
                weights,rng,_=starts[owner]
                base.load_state_dict(weights,strict=True);base.zero_grad(set_to_none=True);restore_rank_state(base,rng)
        if directory is not None:write_json(Path(directory)/'probe.json',evidence)
