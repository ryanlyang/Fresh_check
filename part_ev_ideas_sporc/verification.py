"""Unchanged method math plus independent actual-DDP/SyncBN integration gates."""
import copy
from contextlib import nullcontext
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision
from part_ev_state_compare.model import state_branches
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from .logit_identity import compare as compare_logits


def create(ctx):
    R,S=ctx.runtime,ctx.restart;V=ctx.local_verification;PARITY=ctx.config.PARITY
    def close(a,b,*,gradient=False,amp=False,ddp=False):
        if ddp:rtol=PARITY['ddp_gradient_rtol' if gradient else 'ddp_forward_rtol'];atol=PARITY['ddp_atol']
        else:
            prefix='amp_' if amp else '';kind='gradient' if gradient else 'forward'
            rtol=PARITY[prefix+kind+'_rtol'];atol=PARITY[prefix+kind+'_atol']
        torch.testing.assert_close(a,b,rtol=rtol,atol=atol)

    def pipeline(base):
        result={'trimmer':base.mod.trimmer,'embedding':base.mod.embed,'pairs':base.mod.pair_embed,'classifier':base.mod.fc,
            **{f'class_{i}':b for i,b in enumerate(base.mod.cls_blocks)}}
        result.update({f'particle_{i}':b for i,b in enumerate(base.mod.blocks[:7] if ctx.config.method=='hypothesis' else base.mod.blocks)})
        if ctx.config.method=='hypothesis':result.update({f'mha_{i}':b.attn.attention.reference for i,b in enumerate(base.mod.blocks)})
        return result

    def initial_identity(device,rank,world,*,amp=False):
        native,_,_,_=R.fresh('control',device,world,trim=True);initial=capture_rank_state(native)
        candidate,_,_,_=R.fresh('candidate',device,world,trim=True)
        S.compare(capture_rank_state(candidate),initial,exact=True)
        keys=set(native.state_dict());layout=state_inventory(native)
        shared=lambda b:{n:t for n,t in b.state_dict().items() if n in keys}
        if state_inventory(candidate,keys)!=layout:raise ValueError('Shared native registration changed')
        exact_state(shared(candidate),shared(native),layout)
        R.seed_everything(190)
        with torch.no_grad():
            for branch in state_branches(native):branch.output.normal_(std=.02)
        state=candidate.state_dict();state.update(native.state_dict());candidate.load_state_dict(state,strict=True)
        exact_state(shared(candidate),shared(native),layout)
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device)
        owners={'native':native,'candidate':candidate};starts={};handles=[];counts={}
        try:
            for name,base in owners.items():
                base.train();base.mod.trimmer._counter=5;base.zero_grad(set_to_none=True);R.seed_everything(601+rank)
                starts[name]=(copy.deepcopy(base.state_dict()),copy.deepcopy(capture_rank_state(base)),state_inventory(base))
                for key,module in pipeline(base).items():
                    handles.append(module.register_forward_hook(lambda m,a,o,n=name,k=key:counts[n].__setitem__(k,counts[n].get(k,0)+1)))
            def trial(name):
                owner='native' if name.startswith('native') else 'candidate';base=owners[owner]
                weights,rng,inventory=starts[owner]
                base.load_state_dict(weights,strict=True);base.zero_grad(set_to_none=True);restore_rank_state(base,rng)
                exact_state(base.state_dict(),weights,inventory);S.compare(capture_rank_state(base),rng,exact=True)
                if any(p.grad is not None for p in base.parameters()):raise ValueError('Probe gradients not cleared')
                counts[owner]={}
                with (ctx.model.native_identity() if owner=='candidate' else nullcontext()),model_precision(base,device,training=amp):
                    logits=base(*values);loss=F.cross_entropy(logits.float(),y)
                loss.backward()
                if counts[owner]!={k:1 for k in pipeline(base)}:raise ValueError('Native path call coverage changed')
                if not R.finite_state(base.state_dict()) or not torch.isfinite(loss):raise ValueError('Nonfinite native identity')
                for n,p in base.named_parameters():S.compare(p,weights[n],exact=True)
                grads={n:p.grad.detach().clone() for n,p in base.named_parameters() if n in keys and p.grad is not None}
                if set(grads)!={n for n,p in native.named_parameters()} or not R.finite_state(grads):raise ValueError('Missing native gradient')
                return dict(logits=logits.detach().clone(),loss=loss.detach().clone(),gradients=grads,
                    state={n:t.detach().clone() for n,t in shared(base).items()},rng=capture_rank_state(base),calls=dict(counts[owner]))
            # Fixed one-per-model warmup; no optimization, retry loop or relaxed bound.
            trial('native_warmup');trial('candidate_warmup')
            rows={name:trial(name) for name in ctx.config.PROBE_POLICY['measured_trials']}
            comparisons={}
            for label,a,b in [('native_repeat','native_a','native_b'),('candidate_repeat','candidate_a','candidate_b'),
                              ('native_vs_candidate','native_a','candidate_a'),('native_vs_candidate_repeat','native_b','candidate_b')]:
                left,right=rows[a],rows[b]
                logit_contract=compare_logits(right['logits'],left['logits'],method=ctx.config.method,amp=amp,
                    candidate_actual=b.startswith('candidate'),candidate_expected=a.startswith('candidate'),close=close)
                close(right['loss'],left['loss'],amp=amp)
                for n,g in left['gradients'].items():close(right['gradients'][n],g,gradient=True,amp=amp)
                S.compare(right['rng'],left['rng'],exact=True)
                comparisons[label]=dict(passed=True,rng_exact=True,original_gradients=len(left['gradients']),
                    post_forward_state=post_forward_state(right['state'],left['state'],layout,ctx.config.IDENTITY_POLICY))
                if logit_contract is not None:comparisons[label]['logit_identity']=logit_contract
            return dict(passed=True,amp=amp,policy=ctx.config.PROBE_POLICY,initial_exact=True,
                full_restores_exact=True,gradients_cleared=True,optimizer_steps=0,retries=0,warmups_per_model=1,
                measured_trials=list(rows),native_pipeline=rows['candidate_a']['calls'],comparisons=comparisons)
        finally:
            for handle in handles:handle.remove()

    def active_parity(arm,device,rank,world,*,amp=False):
        # SyncBN is active on both ranks, but this local dense/fast comparison
        # intentionally has no DDP gradient reducer; distributed() tests that.
        fast,_,_,_=R.fresh(arm,device,1,trim=False,training_world=2 if world==2 else None);V.activate(fast)
        slow=copy.deepcopy(fast)
        if arm=='candidate':
            if ctx.config.method=='hypothesis':slow.mod.__class__=V.DenseTransformer;slow.mod.hypothesis_checkpointed=False
            elif ctx.config.method=='decay':slow.mod.decay_hypotheses.__class__=V.DenseHead;slow.mod.decay_hypotheses.checkpointed=False
            else:
                for b in slow.mod.blocks:
                    if hasattr(b.attn.attention,'transport'):b.attn.attention.transport_checkpointed=False
        xs,_=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device);records=[]
        for base in (slow,fast):
            base.train();base.zero_grad(set_to_none=True);R.seed_everything(75+rank)
            if base is slow:
                for branch in state_branches(base):branch.eval()
            token=ctx.observations.DENSE.set(base is slow and arm=='candidate') if ctx.config.method=='transport' else None
            try:
                with model_precision(base,device,training=amp):pred=base(*xs);loss=pred.float().square().mean()
                loss.backward()
            finally:
                if token is not None:ctx.observations.DENSE.reset(token)
            records.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
        close(records[1][0],records[0][0],amp=amp)
        for n,g in records[1][1].items():
            if g is None or not torch.isfinite(g).all():raise ValueError('Missing/nonfinite active gradient: '+n)
            close(g,records[0][1][n],gradient=True,amp=amp)
        return dict(passed=True,amp=amp,gradients=len(records[1][1]),syncbn_world=world,
            dense_active_reference=True,checkpoint_backward=True,source_gradients=True)

    def distributed(arm,device,rank,world):
        if world!=2:raise ValueError('Actual two-rank admission required')
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False);R.seed_everything(155);V.activate(base)
        def dropout_off(m):
            for module in m.modules():
                if isinstance(module,nn.Dropout):module.p=0.
                if isinstance(getattr(module,'dropout',None),float):module.dropout=0.
        dropout_off(base);reference=ctx.model.build_model(arm,trim=False).to(device)
        reference.load_state_dict(base.state_dict(),strict=True);dropout_off(reference);reference.train()
        batch=R.fixed_batch(8,13);xs,y=R.tensors(batch,device)
        with model_precision(reference,device,training=False):expected=reference(*xs);F.cross_entropy(expected.float(),y).backward()
        xs,y=R.tensors(R.split_batch(batch,rank,world),device)
        with model_precision(base,device,training=False):actual=model(*xs);F.cross_entropy(actual.float(),y).backward()
        close(actual,expected[rank*4:(rank+1)*4],ddp=True)
        for n,p in base.named_parameters():close(p.grad,dict(reference.named_parameters())[n].grad,gradient=True,ddp=True)
        for particles in (1,1 if rank==0 else 9):
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,particles),rank,world),device)
            R.step(base,model,opt,scaler,xs,y,0,world,amp=False)
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in base.parameters()):raise ValueError('Degenerate rank graph disconnected')
        return dict(passed=True,world_size=2,global_events=8,fp32=True,dropout=False,
            one_particle=True,unequal_lengths=True,find_unused_parameters=False)

    def learning(arm,device,rank,world):
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        before={n:p.detach().clone() for n,p in base.named_parameters() if ctx.model.head_key(n)}
        initial_scale=scaler.get_scale();initial_lookahead=opt.step_counter;history=[];successes=0
        for attempt in range(32):
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7+attempt%3),rank,world),device);y=(y+attempt)%10
            record=R.step(base,model,opt,scaler,xs,y,attempt,world)
            history.append(dict(attempt=attempt+1,**{k:v for k,v in record.items() if k not in ('precision','mechanism')}))
            successes+=1-record['skipped']
            if successes==16:break
        if successes!=16:raise ValueError('Sixteen successful Ranger updates did not settle within 32 attempts')
        changes={}
        for n,p in base.named_parameters():
            if n not in before:continue
            if p.grad is None or not torch.isfinite(p.grad).all():raise ValueError('Missing new-component gradient')
            group='.'.join(n.split('.')[:-1]);changes[group]=changes.get(group,0.)+float((p.detach()-before[n]).double().square().sum())
        if any(v<=0 for v in changes.values()):raise ValueError('A new component failed to learn')
        return base,model,opt,scaler,dict(passed=True,successful_updates=16,attempts=len(history),skips=len(history)-16,
            history=history,initial_scale=initial_scale,initial_lookahead=initial_lookahead,changes=changes,lookahead_crossed=True)

    def rejection(arm,device,rank,world):
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        for invalid in ('empty','nonfinite'):
            xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
            if rank==0:
                if invalid=='empty':xs[-1][0]=False
                else:xs[1][0,0,0]=torch.nan
            caught=False
            try:R.step(base,model,opt,scaler,xs,y,0,world)
            except (ValueError,FloatingPointError):caught=True
            if not R.agree(caught,device,world):raise ValueError('Rank-local invalid input not rejected coherently')
        xs,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device);settled=0
        for attempt in range(32):
            result=R.step(base,model,opt,scaler,xs,y,attempt,world);settled=settled+1 if not result['skipped'] else 0
            if settled==2:break
        if settled!=2:raise ValueError('Overflow probe failed to settle')
        saved=copy.deepcopy(opt.state_dict());parameters=[p.detach().clone() for p in base.parameters()]
        opt.zero_grad(set_to_none=True)
        with model_precision(base,device,training=True):loss=F.cross_entropy(model(*xs).float(),y)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        if rank==0:next(p for p in base.parameters() if p.grad is not None).grad.view(-1)[0]=torch.inf
        if R.optimizer_step(opt,scaler,list(base.parameters()),device,world)!=1:raise ValueError('Rank-local overflow did not skip both replicas')
        S.compare(opt.state_dict(),saved,exact=True)
        for actual,expected in zip(base.parameters(),parameters):S.compare(actual,expected,exact=True)
        if R.step(base,model,opt,scaler,xs,y,3,world)['skipped']:raise ValueError('Finite update after controlled overflow failed')
        caught=False
        try:R.all_call(lambda:(_ for _ in ()).throw(OSError('rank-local fixture')) if rank==0 else None,world)
        except RuntimeError:caught=True
        if not R.agree(caught,device,world):raise ValueError('Rank-local I/O not propagated')
        previous=R.STOP
        try:
            R.STOP=rank==0
            if not R.stopping(device,world):raise ValueError('Rank-local stop not coordinated')
        finally:R.STOP=previous
        return dict(passed=True,empty_input=True,nonfinite=True,rank_local_io=True,stop=True,
            overflow=dict(tested=True,passed=True,successful_after=True,rank_local=True))

    def components(device):
        # Original local math/source/arity gates are retained on each actual
        # A100. They deliberately use independent native-BN models; the gates
        # above, separately, prove actual DDP/SyncBN integration.
        result={'math_oracle':V.oracle(device)}
        for amp,label in ((False,'fp32'),(True,'amp')):
            result['boundaries_'+label]=V.boundaries(device,amp=amp)
            result['active_local_'+label]=V.active_parity(ctx.config.source_arm,device,amp=amp)
            if ctx.config.method=='transport':result['primitive_'+label]=V.primitive(device,amp=amp)
            else:result['source_'+label]=V.source_identity(device,amp=amp)
        if ctx.config.method=='decay':result.update(call_audit=V.call_audit(device),physical_contract=V.physical_contract(device))
        base,model,opt,scaler,proof=V.learning(ctx.config.source_arm,device)
        result['local_learning']=proof
        del base,model,opt,scaler
        result['local_rejection']=V.rejection(ctx.config.source_arm,device)
        if any(r.get('passed') is not True for r in result.values()):raise ValueError('Incomplete source-method correctness')
        return dict(passed=True,device='A100',local_native_bn=True,checks=result)

    exported=locals()
    return SimpleNamespace(**{n:exported[n] for n in ('close','pipeline','initial_identity','active_parity','distributed','learning','rejection','components')})
