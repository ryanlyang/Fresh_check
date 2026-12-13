"""Independent finite-program, mechanism, native and trainability proofs."""
from copy import deepcopy
import types
from unittest.mock import patch
import math
import numpy as np
import torch
from torch.nn import functional as F
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PARITY,IDENTITY_POLICY
from .matching import match,direction
from .relations import make_relation_operators,template_moments
from .objective import relation_terms,objective
from .summaries import assemble_features
from .head import RelationalTemplateHead
from .model import build_model,head_key
from . import runtime as R,oracle,fixtures
from .math_verification import math_checks,comparison

def dense_from_operators(relations):
    dense,_,powers=relations
    d=powers[:,:,1]
    tracking=(d[:,:,:,None]-d[:,:,None,:]).square()/4
    n=dense.shape[-1];mask=powers[:,0,0].bool()
    pairs=mask[:,:,None]&mask[:,None,:]&~torch.eye(n,device=dense.device,dtype=torch.bool)[None]
    tracking=torch.where(pairs[:,None],tracking,0.)
    return torch.stack((dense[:,0],tracking[:,0],tracking[:,1],dense[:,1]),1)

def reference_solver(cost,a,b,valid,relations,beta,nu,**_):
    return oracle.finite(cost,a,b,valid,dense_from_operators(relations),beta,nu)

def reference_readout(self,x,atoms,a,b,bhat,delta,valid,cost,p,logp,dense,squares,powers,beta,nu,z):
    f,s=oracle.summaries(x,atoms,a,b,bhat,delta,valid,cost,p,logp,dense_from_operators((dense,squares,powers)),beta,nu)
    encoded=F.gelu(self.atom_out(F.gelu(self.atom_hidden(f.to(self.atoms.dtype)))))
    with torch.autocast(x.device.type,enabled=False):
        mean=(encoded.double()*bhat.double()[None,:,:,None]).sum(2)
        lme=(encoded.double()+bhat.double().log()[None,:,:,None]).logsumexp(2)
        fusion=torch.cat([mean,lme,z.double()[:,None,:].expand(-1,10,-1),s],-1).to(self.atoms.dtype)
    out=F.gelu(self.score_hidden(fusion))
    with torch.autocast(x.device.type,enabled=False):
        raw=self.output(out.to(self.atoms.dtype)).squeeze(-1)
        n=valid.sum(-1).to(raw.dtype)
        correction=(raw-raw.mean(-1,keepdim=True))*((n-1)/(n+3))[:,None]
    return correction,torch.ones_like(raw,dtype=torch.bool),f,s

def active(device,*,amp=False):
    cases=[];union=set()
    for n in (3,7):
        seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
        slow=build_model(trim=False,checkpointed=False).to(device);slow.load_state_dict(fast.state_dict())
        slow.mod.relational_template._readout=types.MethodType(reference_readout,slow.mod.relational_template)
        def oracle_forward(self,h,z,f,v):
            correction,flags,_=self.forward_details(h,z,f,v,solver=reference_solver)
            return correction,flags
        slow.mod.relational_template.forward=types.MethodType(oracle_forward,slow.mod.relational_template)
        xs,y=R.tensors(R.fixed_batch(4,n),device);xs[3][1,0,1::2]=False
        outputs=[];losses=[];gradients=[]
        for target in (slow,fast):
            seed_everything(991);target.train()
            with model_precision(target,device,training=amp):
                output=target(*xs);loss=F.cross_entropy(output.float(),y)
            loss.backward();outputs.append(output.detach());losses.append(loss.detach())
            gradients.append({k:p.grad.detach().clone() for k,p in target.named_parameters() if p.grad is not None})
        fr,fa=(2e-3,2e-3) if amp else (2e-4,2e-5);gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
        if set(gradients[0])!=set(gradients[1]) or len(gradients[1])!=309:raise ValueError('Missing native/head gradients')
        proof={k:comparison(gradients[1][k],gradients[0][k],gr,ga) for k in gradients[1]}
        union.update(k for k,g in gradients[1].items() if g.count_nonzero())
        cases.append(dict(n=n,value=comparison(outputs[1],outputs[0],fr,fa),loss=comparison(losses[1],losses[0],fr,fa),gradients=proof))
    names={n for n,_ in fast.named_parameters()}
    if union!=names or len([n for n in union if head_key(n)])!=24 or len([n for n in union if '.state.' in n])!=32:
        raise ValueError('Inactive head/native route over diverse fixtures')
    return dict(passed=True,amp=amp,cases=cases,parameters=2358233,gradient_tensors=309,
        active_parameters=sorted(union),execution='gh200' if device.type=='cuda' else 'cpu')

def failures(device):
    rejected=[]
    from . import relations as rel,matching as solver
    for kind in ('empty','nan','inf','shape','processed_tracking','atom_norm','marginal','moments','polynomial','self_exclusion'):
        model,opt,scaler=R.fresh('candidate',device,trim=False);xs,y=R.tensors(R.fixed_batch(2,3),device)
        if kind=='empty':xs[-1].zero_()
        if kind in ('nan','inf'):xs[1][0,0,0]=float(kind)
        if kind=='shape':xs[0]=xs[0][:,:1]
        if kind=='processed_tracking':xs[1][0,11,0]=2
        if kind=='atom_norm':
            with torch.no_grad():model.mod.relational_template.atoms[0,0].zero_()
        saved={n:p.detach().clone() for n,p in model.named_parameters()}
        from contextlib import ExitStack
        with ExitStack() as stack:
            if kind=='marginal':
                original=solver._outer
                def bad(*args):
                    lp,r,c,h,*rest=original(*args);return lp+.1,r+1,c+1,h&False,*rest
                stack.enter_context(patch.object(solver,'_outer',bad))
            if kind=='moments':
                import part_ev_relational_template.head as headmodule
                original=headmodule.template_moments
                def bad(e):
                    be,nu=original(e);return be,nu-10
                stack.enter_context(patch.object(headmodule,'template_moments',bad))
            if kind in ('polynomial','self_exclusion'):
                import part_ev_relational_template.objective as obj
                original=obj.relation_terms
                def bad(*args):
                    result=original(*args);result.energy=result.energy-10;result.w=tuple(w-10 for w in result.w);return result
                # Both solver and readout must see the same injected corruption.
                stack.enter_context(patch.object(solver,'relation_terms',bad))
                import part_ev_relational_template.summaries as sm
                stack.enter_context(patch.object(sm,'relation_terms',bad))
            try:R.step(model,opt,scaler,xs,y,0,amp=device.type=='cuda')
            except (ValueError,FloatingPointError):rejected.append(kind)
            else:raise ValueError('Invalid numerical forward reached backward: '+kind)
        if opt.step_counter or any(p.grad is not None or not torch.equal(saved[n],p) for n,p in model.named_parameters()):raise ValueError('Failure reached optimizer')
    return dict(passed=True,cases=rejected,rejected_cases=len(rejected),before_backward=True)

def execution(device):
    # Boundary tests also verify one native execution and exception cleanup.
    result=boundaries(device,amp=device.type=='cuda')
    from .observations import collect
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    slow=build_model(trim=False,checkpointed=False).to(device);slow.load_state_dict(fast.state_dict())
    xs,y=R.tensors(R.fixed_batch(4,3),device);outputs=[];gradients=[];states=[];observations=[]
    for target in (fast,slow):
        seed_everything(201)
        with collect() as row,model_precision(target,device,training=device.type=='cuda'):
            a=target(*xs);b=target(*(v.clone() for v in xs))
            (F.cross_entropy(a.float(),y)+F.cross_entropy(b.float(),y)).backward()
        outputs.append((a.detach(),b.detach()));observations.append(row)
        gradients.append({n:p.grad.detach().clone() for n,p in target.named_parameters()})
        states.append(capture_rank_state(target))
    from .restart import compare
    compare(states[0],states[1],exact=True)
    fr,fa=(2e-3,2e-3) if device.type=='cuda' else (2e-4,2e-5)
    gr,ga=(1e-2,1e-3) if device.type=='cuda' else (1e-3,2e-4)
    if observations[0]!=observations[1]:
        # Recompute never records diagnostics; normal forward counts agree.
        for group in [*('outer_'+str(i) for i in range(8)),'summary']:
            if {k:v['count'] for k,v in observations[0][group].items()}!={k:v['count'] for k,v in observations[1][group].items()}:raise ValueError('Diagnostics double-counted on recompute')
    return dict(result,execution='gh200' if device.type=='cuda' else 'cpu',checkpoint_rng_exact=True,
        values=[comparison(a,b,fr,fa) for a,b in zip(*outputs)],
        gradients={n:comparison(gradients[0][n],gradients[1][n],gr,ga) for n in gradients[0]},diagnostics_not_double_counted=True)


def activate(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)
        if hasattr(model.mod,'relational_template'):
            head=model.mod.relational_template
            head.output.weight.normal_(std=.02)
            for module in (head.source_score,head.background_score,head.delta_score):
                module.weight.normal_(std=.1);module.bias.normal_(std=.1)
            head.target_logits.normal_(std=.1)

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
    for n in (1,2,7,8,17,65,97,128):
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
    handle=model.mod.relational_template.register_forward_pre_hook(fail)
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
    model,opt,scaler=R.fresh('candidate',device,trim=False);values,y=R.tensors(fixtures.learning_batch(),device)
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
    if len(successes)!=16 or active!=set(initial) or not {n for n in initial if head_key(n)}<=changed or not {n for n in initial if '.state.' in n}<=changed or sum(successes[-4:])>=sum(successes[:4]):raise ValueError('Actual relational Ranger learning/route gate failed')
    result=dict(passed=True,successful_updates=16,attempts=len(history),history=history,initial_scale=initial_scale,initial_parameter_sha256=initial_hash,
        initial_lookahead=0,active_parameters=sorted(active),changed_parameters=sorted(changed),initial_loss_mean=sum(successes[:4])/4,
        final_loss_mean=sum(successes[-4:])/4,execution='gh200' if device.type=='cuda' else 'cpu')
    if _repeat:
        from . import restart as S
        from .engine import initial_state
        authority=dict(probe='relational_template_fresh_repeat_v1')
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
    model,opt,_=R.fresh('candidate',device,trim=False);scaler=torch.amp.GradScaler(device.type,enabled=True)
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
