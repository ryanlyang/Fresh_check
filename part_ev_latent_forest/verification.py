"""Independent-head, native identity and actual CE/Ranger verification."""
from copy import deepcopy
import types
import torch
from torch.nn import functional as F
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PARITY,IDENTITY_POLICY
from .model import build_model,head_key
from . import runtime as R,fixtures
from .observations import collect
from .math_verification import math_checks

def activate(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)
        if hasattr(model.mod,'latent_forest'):
            head=model.mod.latent_forest;head.output.weight.normal_(std=.02)
            head.root_score.weight.normal_(std=.1);head.alpha_score.weight.normal_(std=.05)

def active(device,*,amp=False):
    from .oracle import reference_core
    cases=[];union=set()
    for n in (3,7):
        fast=build_model(trim=False).to(device);activate(fast)
        slow=build_model(trim=False,checkpointed=False).to(device);slow.load_state_dict(fast.state_dict())
        head=slow.mod.latent_forest
        def reference(self,h,z,f,v):
            correction,healthy,_=self.forward_details(h,z,f,v,core_fn=reference_core)
            return correction,healthy
        head.forward=types.MethodType(reference,head)
        xs,y=R.tensors(R.fixed_batch(4,n),device)
        if n==7:xs[3][:,0,5:]=False  # Five valid nodes, nontrivial padded oracle.
        xs[0][:,0]=torch.linspace(-.3,.4,n,device=device)
        outputs=[];grads=[];losses=[]
        for model in (slow,fast):
            seed_everything(991);model.train()
            with model_precision(model,device,training=amp):
                pred=model(*xs);loss=F.cross_entropy(pred.float(),y)
            loss.backward();outputs.append(pred.detach());losses.append(loss.detach())
            grads.append({name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None})
        fr,fa=(2e-3,2e-3) if amp else (2e-4,2e-5);gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
        expected={name for name,_ in fast.named_parameters()}
        if set(grads[0])!=expected or set(grads[1])!=expected:raise ValueError('Missing active native/forest gradient')
        union.update(name for name,g in grads[1].items() if bool(g.isfinite().all()) and bool(g.count_nonzero()))
        cases.append(dict(n=n,value=comparison(outputs[1],outputs[0],fr,fa),loss=comparison(losses[1],losses[0],fr,fa),
            gradients={name:comparison(grads[1][name],grads[0][name],gr,ga) for name in expected}))
    if union!=expected:raise ValueError('Forest active-gradient union incomplete: '+str(sorted(expected-union)))
    return dict(passed=True,execution='gh200' if device.type=='cuda' else 'cpu',amp=amp,
        parameters=2383690,gradient_tensors=len(expected),active_parameters=sorted(union),cases=cases)

def execution(device):
    result=boundaries(device,amp=device.type=='cuda');eager=build_model(trim=False,checkpointed=False).to(device)
    activate(eager);checked=build_model(trim=False).to(device);checked.load_state_dict(eager.state_dict())
    xs,y=R.tensors(R.fixed_batch(4,7),device);outputs=[];gradients=[];rows=[];rng=[]
    for model in (eager,checked):
        seed_everything(201)
        with collect() as row,model_precision(model,device,training=device.type=='cuda'):
            a=model(*xs);b=model(*(x.clone() for x in xs));(F.cross_entropy(a.float(),y)+F.cross_entropy(b.float(),y)).backward()
        outputs.append((a.detach(),b.detach()));gradients.append({n:p.grad.detach().clone() for n,p in model.named_parameters()})
        rows.append(row);rng.append(capture_rank_state(model))
    from .restart import compare
    compare(rng[0],rng[1],exact=True)
    if rows[0]!=rows[1]:raise ValueError('Checkpoint health differs or accumulated twice')
    fr,fa=(2e-3,2e-3) if device.type=='cuda' else (2e-4,2e-5);gr,ga=(1e-2,1e-3) if device.type=='cuda' else (1e-3,2e-4)
    return dict(result,execution='gh200' if device.type=='cuda' else 'cpu',checkpoint_rng_exact=True,
        values=[comparison(a,b,fr,fa) for a,b in zip(*outputs)],
        gradients={n:comparison(gradients[1][n],gradients[0][n],gr,ga) for n in gradients[0]},diagnostics_not_double_counted=True)

def failures(device):
    from unittest.mock import patch
    from contextlib import ExitStack
    from . import head as hm,inference as im
    from .restart import cpu_copy,compare
    rejected=[]
    cases=('negative_weights','nan_weights','invalid_roots','asymmetry','factor_failure','non_spd','fixed_buffer','wrong_joint',
           'double_entropy','dummy_roots','bad_mask','empty_jet','tracking','nonfinite','dimensions','labels')
    for kind in cases:
        model,opt,scaler=R.fresh('forest',device,trim=False);xs,y=R.tensors(R.fixed_batch(4,3),device)
        xs[3][1,0,1]=False;original=cpu_copy(dict(model.named_parameters()));optimizer=cpu_copy(opt.state_dict())
        with ExitStack() as stack:
            graph=hm.graph
            if kind in ('negative_weights','nan_weights','invalid_roots','asymmetry'):
                def corrupt(*args,kind=kind,**kwargs):
                    w,q,a=graph(*args,**kwargs);w=w.clone();q=q.clone()
                    if kind=='negative_weights':w[:,0,1]=w[:,1,0]=-1
                    elif kind=='nan_weights':w[:,0,1]=float('nan')
                    elif kind=='invalid_roots':q[:,0]=0
                    else:w[:,0,1]+=1
                    return w,q,a
                stack.enter_context(patch.object(hm,'graph',corrupt))
            if kind=='factor_failure':
                original_factor=torch.linalg.cholesky_ex
                def bad_factor(*a,**kw):
                    chol,info=original_factor(*a,**kw);return chol,torch.ones_like(info)
                stack.enter_context(patch.object(torch.linalg,'cholesky_ex',bad_factor))
            if kind=='non_spd':
                original_typed=im.typed
                def negative_matrix(name,value):return -value if name=='matrix' else original_typed(name,value)
                stack.enter_context(patch.object(im,'typed',negative_matrix))
            if kind in ('wrong_joint','double_entropy'):
                original_summary=im.summaries
                def bad_summary(*a,kind=kind,**kw):
                    result=original_summary(*a,**kw)
                    if kind=='wrong_joint':result['joint']=result['joint']+.1
                    else:result['entropy']=result['entropy']*2
                    return result
                stack.enter_context(patch.object(im,'summaries',bad_summary))
            if kind=='dummy_roots':
                original_typed=im.typed
                def bad_kernel(name,value):
                    value=original_typed(name,value)
                    return value+torch.diag_embed((~xs[3][:,0]).to(value.dtype)) if name=='kernel' else value
                stack.enter_context(patch.object(im,'typed',bad_kernel))
            if kind=='bad_mask':xs[3]=xs[3].float();xs[3][0,0,0]=.5
            if kind=='empty_jet':xs[3][0]=False
            if kind=='tracking':xs[1][:,11]=2
            if kind=='nonfinite':xs[1][0,0,0]=float('nan')
            if kind=='dimensions':xs[1]=xs[1][:,:16]
            if kind=='fixed_buffer':model.mod.latent_forest.joint_weights[0]=2
            try:
                if kind=='labels':model.mod.latent_forest(*fixtures.core(particles=3),labels=y)
                else:R.step(model,opt,scaler,xs,y,0,amp=device.type=='cuda')
            except TypeError:
                if kind!='labels':raise
                rejected.append(kind)
            except (ValueError,FloatingPointError):rejected.append(kind)
            else:raise ValueError('Invalid forest result reached backward: '+kind)
        if any(p.grad is not None for p in model.parameters()):raise ValueError('Invalid forest reached backward')
        compare(cpu_copy(dict(model.named_parameters())),original,exact=True);compare(cpu_copy(opt.state_dict()),optimizer,exact=True)
        if model._state_pair_cache.stem is not None:raise ValueError('Invalid forward left native cache')
    return dict(passed=True,cases=rejected,rejected_cases=len(rejected),before_backward=True)

def identity(device,*,amp=False):
    seed_everything(101);native=build_model('control',trim=False).to(device)
    seed_everything(101);candidate=build_model(trim=False).to(device)
    layout=state_inventory(native)
    common=lambda model:{k:v for k,v in model.state_dict().items() if not head_key(k)}
    exact_state(common(candidate),common(native),layout)
    values,y=R.tensors(R.fixed_batch(10,7),device);outputs=[];states=[];rng=[];grads=[]
    for model in (native,candidate):
        seed_everything(991);model.train();model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            pred=model(*values);F.cross_entropy(pred.float(),y).backward()
        outputs.append(pred.detach());states.append(deepcopy(common(model)))
        rng.append(capture_rank_state(model))
        grads.append({n:p.grad.detach().clone() for n,p in model.named_parameters()
                      if p.grad is not None and not head_key(n)})
    torch.testing.assert_close(outputs[1].float(),outputs[0].float(),rtol=PARITY['forward_rtol'],atol=PARITY['forward_atol'])
    if grads[0].keys()!=grads[1].keys():raise ValueError('Native gradient inventory changed')
    for name in grads[0]:
        torch.testing.assert_close(grads[1][name],grads[0][name],rtol=PARITY['gradient_rtol'],atol=PARITY['gradient_atol'])
    from .restart import compare
    compare(rng[1],rng[0],exact=True)
    state=post_forward_state(states[1],states[0],layout,IDENTITY_POLICY)
    return dict(passed=True,initial_exact=True,post_forward_state=state,native_rng_exact=True,
                shared_gradient_tensors=len(grads[0]),amp=amp,
                value=comparison(outputs[1].float(),outputs[0].float(),PARITY['forward_rtol'],PARITY['forward_atol']),
                gradients={n:comparison(grads[1][n],grads[0][n],PARITY['gradient_rtol'],PARITY['gradient_atol']) for n in grads[0]})

def boundaries(device,*,amp=False):
    seed_everything(101);model=build_model(trim=False).to(device).eval();activate(model)
    tested=[]
    for n in (1,2,3,7,17,63,64,65,97,128):
        values,_=R.tensors(R.fixed_batch(2,n),device)
        if n>2:values[3][1,0,1::2]=False
        model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            a=model(*values);b=model(*values);(a.float().square().mean()+b.float().square().mean()).backward()
        if not bool(a.isfinite().all()) or any(p.grad is None or not bool(p.grad.isfinite().all()) for p in model.parameters()):
            raise ValueError('Boundary forward/backward failed')
        if model._state_pair_cache.stem is not None:raise ValueError('State cache survived forward')
        tested.append(n)
    values,_=R.tensors(R.fixed_batch(3,7),device);order=torch.tensor([4,1,6,0,3,2,5],device=device)
    with torch.no_grad(),model_precision(model,device,training=amp):
        expected=model(*values);permuted=model(*(v[:,:,order] for v in values));single=model(*(v[:1] for v in values))
    rtol,atol=(2e-3,2e-3) if amp else (2e-4,2e-5)
    torch.testing.assert_close(permuted,expected,rtol=rtol,atol=atol)
    torch.testing.assert_close(single,expected[:1],rtol=rtol,atol=atol)
    calls={};handles=[]
    modules={'trimmer':model.mod.trimmer,'embed':model.mod.embed,'pairs':model.mod.pair_embed,'fc':model.mod.fc}
    modules.update({f'block{i}':b for i,b in enumerate(model.mod.blocks)})
    modules.update({f'class{i}':b for i,b in enumerate(model.mod.cls_blocks)})
    modules.update({f'mha{i}':b.attn.attention.reference for i,b in enumerate(model.mod.blocks)})
    try:
        for name,module in modules.items():
            def count(_m,_a,_v,name=name):calls[name]=calls.get(name,0)+1
            handles.append(module.register_forward_hook(count))
        with torch.no_grad(),model_precision(model,device,training=amp):model(*values)
    finally:
        for handle in handles:handle.remove()
    if calls!={n:1 for n in modules}:raise ValueError('Native call order/count changed')
    def fail(*_):raise ValueError('injected stage failure')
    handle=model.mod.latent_forest.register_forward_pre_hook(fail)
    try:
        try:model(*values)
        except ValueError as exc:
            if str(exc)!='injected stage failure':raise
        else:raise ValueError('Exception fixture not exercised')
    finally:handle.remove()
    if model._state_pair_cache.stem is not None:raise ValueError('Cache survived exception')
    return dict(passed=True,amp=amp,multiplicities=tested,two_forwards=True,checkpoint_backward=True,
        permutation=True,batch_isolation_eval=True,exception_cleanup=True,native_calls=calls)


def comparison(actual,reference,rtol,atol):
    a=actual.detach().double().flatten();b=reference.detach().double().flatten()
    if a.shape!=b.shape or not a.numel() or not bool(torch.isfinite(a).all()&torch.isfinite(b).all()):raise ValueError('Malformed independent comparison')
    ratio=(a-b).abs()/(atol+rtol*b.abs());i=int(ratio.argmax())
    row=dict(actual=float(a[i]),reference=float(b[i]),maximum_error=float((a-b).abs().max()),
        maximum_tolerance_ratio=float(ratio[i]),rtol=rtol,atol=atol,elements=a.numel())
    if row['maximum_tolerance_ratio']>1:raise ValueError('Independent reference bound: '+str(row))
    return row


def learning(device,*,_repeat=True,_raw_sink=None):
    from . import runtime as R
    model,opt,scaler=R.fresh('forest',device,trim=False);values,y=R.tensors(fixtures.learning_batch(),device)
    initial={n:p.detach().clone() for n,p in model.named_parameters()};history=[];active=set();successes=[];initial_scale=scaler.get_scale()
    initial_hash=R.parameter_digest(model)
    from .observations import raw_capture
    with raw_capture(_raw_sink) as raw:
        for index in range(64):
            row=R.step(model,opt,scaler,values,y,index,audit=index==0,amp=device.type=='cuda');history.append(row)
            active.update(n for n,p in model.named_parameters() if p.grad is not None and bool(p.grad.isfinite().all()) and bool(p.grad.count_nonzero()))
            if not row['skipped']:successes.append(row['loss'])
            if len(successes)==16:break
    changed={n for n,p in model.named_parameters() if not torch.equal(p.detach(),initial[n])}
    if len(successes)!=16 or active!=set(initial) or not {n for n in initial if head_key(n)}<=changed or not {n for n in initial if '.state.' in n}<=changed or sum(successes[-4:])>=sum(successes[:4]):raise ValueError('Actual forest Ranger learning/route gate failed')
    result=dict(passed=True,successful_updates=16,attempts=len(history),history=history,initial_scale=initial_scale,initial_parameter_sha256=initial_hash,
        initial_lookahead=0,active_parameters=sorted(active),changed_parameters=sorted(changed),initial_loss_mean=sum(successes[:4])/4,
        final_loss_mean=sum(successes[-4:])/4,execution='gh200' if device.type=='cuda' else 'cpu')
    if _repeat:
        from . import restart as S
        from .engine import initial_state
        authority=dict(probe='latent_forest_fresh_repeat_v1')
        def packet(m,o,s,evidence):
            state=initial_state();state.update(step=evidence['attempts'],successful_updates=16,
                amp_skipped_steps=evidence['attempts']-16,train_batches_consumed=evidence['attempts'],
                last_health=deepcopy(next(r['diagnostics'] for r in reversed(evidence['history']) if r['diagnostics'])))
            return S.snapshot(m,o,s,state,authority)
        reference=packet(model,opt,scaler,result)
        other_raw={};again,ao,asc,other=learning(device,_repeat=False,_raw_sink=other_raw);actual=packet(again,ao,asc,other);errors={}
        if other['initial_parameter_sha256']!=initial_hash:raise ValueError('Fresh repeat initializer changed')
        from .health import comparison_raw
        with comparison_raw(other_raw,raw):S.compare(actual,reference,errors=errors)
        if len(other['history'])!=len(history):raise ValueError('Fresh-repeat attempted clock changed')
        for a,b in zip(other['history'],history):
            if any(a[k]!=b[k] for k in ('attempt','skipped','lookahead','scale','growth_tracker','learning_rate')) or abs(a['loss']-b['loss'])>min(2e-4,1e-4+1e-5*abs(b['loss'])):
                raise ValueError('Fresh-repeat clock/CE trajectory failed')
        result['fresh_repeat']=dict(passed=True,fresh_initializer=True,attempts=other['attempts'],successful_updates=16,
            initial_parameter_sha256=other['initial_parameter_sha256'],actual_health=actual['state']['last_health'],reference_health=reference['state']['last_health'],**errors)
    return model,opt,scaler,result


def overflow(device):
    from . import runtime as R
    from .restart import cpu_copy,compare
    model,opt,_=R.fresh('forest',device,trim=False);scaler=torch.amp.GradScaler(device.type,enabled=True)
    xs,y=R.tensors(fixtures.learning_batch(10,3),device)
    for index in range(64):
        first=R.step(model,opt,scaler,xs,y,index,amp=device.type=='cuda')
        if not first['skipped']:break
    else:raise ValueError('Initial scaler never settled')
    weights=cpu_copy(dict(model.named_parameters()));optimizer=cpu_copy(opt.state_dict());scale=scaler.get_scale();counter=opt.step_counter
    row=R.step(model,opt,scaler,xs,y,index+1,amp=device.type=='cuda',inject_overflow=True)
    compare(cpu_copy(dict(model.named_parameters())),weights,exact=True);compare(cpu_copy(opt.state_dict()),optimizer,exact=True)
    if row['skipped']!=1 or row['attempt']!=index+2 or row['scale']!=scale/2 or row['lookahead']!=counter:raise ValueError('Actual overflow did not preserve Ranger state')
    return dict(passed=True,skipped=1,optimizer_exact=True,attempt_advanced=True,attempt=row['attempt'],
        successful_before=1,initial_skipped=index,initial_scale=scale,final_scale=row['scale'],lookahead=counter,
        execution='gh200' if device.type=='cuda' else 'cpu_real_scaler')
