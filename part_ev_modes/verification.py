"""Independent head math, unchanged-feature proofs and actual DDP learning gates."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from . import runtime as R,oracles
from .head import MultiModeHead,score,direction
from .model import build_model,head_key
from .config import PARITY,IDENTITY_POLICY,IDENTITY_PROBE_POLICY
from .identity_probe import FEATURES,tensor_evidence
from .restart import compare
from part_ev_state_compare.model import state_branches
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision

def close(a,b,*,gradient=False,amp=False,ddp=False):
    if ddp:rtol=PARITY['ddp_gradient_rtol' if gradient else 'ddp_forward_rtol'];atol=PARITY['ddp_atol']
    else:
        prefix='amp_' if amp else '';kind='gradient' if gradient else 'forward'
        rtol=PARITY[prefix+kind+'_rtol'];atol=PARITY[prefix+kind+'_atol']
    torch.testing.assert_close(a,b,rtol=rtol,atol=atol)

def activate(base):
    with torch.no_grad():
        for state in state_branches(base):state.output.normal_(std=.02)

def dropout_off(base):
    for m in base.modules():
        if isinstance(m,nn.Dropout):m.p=0.
        if isinstance(getattr(m,'dropout',None),float):m.dropout=0.

def oracle(device):
    torch.manual_seed(908)
    head=MultiModeHead().to(device).double()
    z=torch.randn(2,128,device=device,dtype=torch.float64,requires_grad=True)
    actual=head(z);expected=oracles.logits(z,head.prototypes,head.class_bias,head.raw_scale)
    torch.testing.assert_close(actual,expected,rtol=1e-9,atol=1e-10)
    params=(z,*head.parameters());probe=torch.randn_like(actual)
    ga=torch.autograd.grad(actual,params,probe,retain_graph=True)
    gb=torch.autograd.grad(expected,params,probe)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    p=head.prototypes.detach();bias=head.class_bias.detach();scale=head.raw_scale.detach()
    one=score(z,p[:,:1],bias,scale)
    torch.testing.assert_close(score(z,p[:,:1].expand_as(p),bias,scale),one,rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(score(z,p.repeat_interleave(2,1),bias,scale),actual,rtol=1e-9,atol=1e-10)
    u=direction(z)[0];v=direction(p)[0]
    scores=((1+63*scale.sigmoid())*torch.einsum('bd,ckd->bck',u,v)).detach().requires_grad_()
    logits=scores.logsumexp(-1)-__import__('math').log(4)+bias
    y=torch.tensor([1,8],device=device)
    grad=torch.autograd.grad(F.cross_entropy(logits,y,reduction='sum'),scores)[0]
    analytic=(logits.softmax(-1)-F.one_hot(y,10))[:,:,None]*scores.softmax(-1)
    torch.testing.assert_close(grad,analytic,rtol=1e-9,atol=1e-10)
    zero=torch.zeros(2,128,device=device,dtype=torch.float64,requires_grad=True)
    normalized=direction(zero)[0];normalized.sum().backward()
    if not zero.grad.isfinite().all():raise ValueError('Zero normalization backward failed')
    return dict(passed=True,precision='fp64',independent_loops=True,gradients=True,
        single_mode=True,duplicates=True,responsibility_gradients=True,finite_zero_backward=True)

def initial_identity(device,rank,world,*,amp=False):
    control,_,control_opt,control_scaler=R.fresh('control',device,world,trim=True);initial=capture_rank_state(control)
    candidate,_,candidate_opt,candidate_scaler=R.fresh('modes',device,world,trim=True)
    compare(capture_rank_state(candidate),initial,exact=True)
    originals={n:t for n,t in control.state_dict().items() if not head_key(n)}
    inventory=state_inventory(control,originals)
    if state_inventory(candidate,originals)!=inventory:raise ValueError('Shared identity inventory changed')
    shared=lambda base:{n:t for n,t in base.state_dict().items() if not head_key(n)}
    exact_state(shared(candidate),originals,inventory)
    R.seed_everything(190);activate(control)
    state=candidate.state_dict();state.update({n:t for n,t in control.state_dict().items() if not head_key(n)})
    candidate.load_state_dict(state)
    exact_state(shared(candidate),shared(control),inventory)
    owners={'native':(control,control_opt,control_scaler),'modes':(candidate,candidate_opt,candidate_scaler)}
    starts={};counts={};handles=[];features={};modules={}
    values,_=R.tensors(R.split_batch(R.fixed_batch(8,11),rank,world),device)
    inputs=[v.detach().clone() for v in values]
    prefix='amp_' if amp else ''
    forward=dict(rtol=PARITY[prefix+'forward_rtol'],atol=PARITY[prefix+'forward_atol'])
    gradient=dict(rtol=PARITY[prefix+'gradient_rtol'],atol=PARITY[prefix+'gradient_atol'])
    for owner,(base,opt,scaler) in owners.items():
        base.train();base.mod.trimmer._counter=5;base.zero_grad(set_to_none=True);R.seed_everything(601+rank)
        starts[owner]=dict(weights=copy.deepcopy(base.state_dict()),layout=state_inventory(base),
            rng=copy.deepcopy(capture_rank_state(base)),optimizer=copy.deepcopy(opt.state_dict()),
            scaler=copy.deepcopy(scaler.state_dict()))
        modules[owner]={'trimmer':base.mod.trimmer,'embedding':base.mod.embed,'pairs':base.mod.pair_embed,
            'classifier':base.mod.fc,**{f'particle_{i}':b for i,b in enumerate(base.mod.blocks)},
            **{f'class_{i}':b for i,b in enumerate(base.mod.cls_blocks)}}

    def restore(owner):
        base,opt,scaler=owners[owner];start=starts[owner]
        base.load_state_dict(start['weights'],strict=True);base.zero_grad(set_to_none=True)
        restore_rank_state(base,copy.deepcopy(start['rng']))
        exact_state(base.state_dict(),start['weights'],start['layout'])
        compare(capture_rank_state(base),start['rng'],exact=True)
        compare(opt.state_dict(),start['optimizer'],exact=True);compare(scaler.state_dict(),start['scaler'],exact=True)
        if any(p.grad is not None for p in base.parameters()):raise ValueError('Identity gradients were not cleared')
        return dict(full_state_exact=True,rank_rng_exact=True,gradients_cleared=True)

    def probe(name):
        owner='native' if name.startswith('native') else 'modes'
        base,opt,scaler=owners[owner];start=starts[owner];restore(owner)
        counts[owner]={};features[owner]={}
        with model_precision(base,device,training=amp):
            base(*values);loss=features[owner]['z'].float().square().mean()
        loss.backward()
        if (counts[owner]!={n:1 for n in modules[owner]} or set(features[owner])!=set(FEATURES)
                or not torch.isfinite(loss)):
            raise ValueError('Native identity call coverage or common-z loss changed')
        rank_state=copy.deepcopy(capture_rank_state(base))
        gradients={n:p.grad.detach().clone() for n,p in base.named_parameters()
            if not head_key(n) and p.grad is not None}
        expected={n for n,p in base.named_parameters() if not head_key(n)}
        if set(gradients)!=expected or any(not torch.isfinite(p).all() for p in gradients.values()):
            raise ValueError('Missing/nonfinite native identity gradient')
        # Check BEFORE restoration so warmup cannot conceal a forward-time
        # parameter or optimizer mutation. Only BN buffers/counters may advance.
        for n,p in base.named_parameters():
            if not torch.isfinite(p).all():raise ValueError('Nonfinite identity parameter')
            compare(p,start['weights'][n],exact=True)
        if state_inventory(base)!=start['layout']:raise ValueError('Identity state registration changed')
        stats=start['layout']['batchnorm_running_stats']
        counters={v['module']+'.num_batches_tracked' for v in stats.values()}
        for n,t in base.state_dict().items():
            if not torch.isfinite(t).all():raise ValueError('Nonfinite identity buffer or parameter')
            if n in stats:continue  # Finite running statistics may advance.
            if n in counters:
                before=start['weights'][n]
                if not (torch.equal(t,before) or torch.equal(t,before+1)):
                    raise ValueError('BatchNorm counter advanced more than once in identity probe')
            else:compare(t,start['weights'][n],exact=True)
        compare(opt.state_dict(),start['optimizer'],exact=True);compare(scaler.state_dict(),start['scaler'],exact=True)
        compare(values,inputs,exact=True)
        if base._state_pair_cache.stem is not None or base.mod.pair_embed._trimmed_mask is not None:
            raise ValueError('Leaked native cache after identity probe')
        record=dict(features={n:t.detach().clone() for n,t in features[owner].items()},gradients=gradients,
            state={n:t.detach().clone() for n,t in shared(base).items()},rng=rank_state,
            checks=dict(name=name,model=owner,amp=amp,forward_backward_calls=1,
                native_pipeline=dict(counts[owner]),full_state_restore_exact=True,rank_rng_restore_exact=True,
                gradients_cleared=True,parameters_unchanged=True,optimizer_unchanged=True,
                scaler_unchanged=True,inputs_unchanged=True))
        features[owner].clear()  # No warmup graph is retained for later calls.
        return record

    try:
        for owner,(base,_,_) in owners.items():
            def count(name,owner=owner):
                def callback(*_):counts[owner][name]=counts[owner].get(name,0)+1
                return callback
            for n,m in modules[owner].items():handles.append(m.register_forward_hook(count(n)))
            # Same H8/class/z features and common scalar probe as before; never
            # classification-gradient/logit parity between different heads.
            for name,m in [('H8',base.mod.blocks[-1]),*[(f'class_{i}',b) for i,b in enumerate(base.mod.cls_blocks)]]:
                handles.append(m.register_forward_hook(lambda m,a,out,n=name,w=owner:features[w].__setitem__(n,out)))
            handles.append(base.mod.fc.register_forward_pre_hook(lambda m,args,w=owner:features[w].__setitem__('z',args[0])))
        # Exactly ONE disposable forward/backward per model, not a retry loop.
        cold={name:probe(name) for name in IDENTITY_PROBE_POLICY['warmup_trials']}
        cold_features={name:tensor_evidence(cold['modes_warmup']['features'][name],
            cold['native_warmup']['features'][name],**forward) for name in FEATURES}
        warmup=[cold[name]['checks'] for name in IDENTITY_PROBE_POLICY['warmup_trials']]
        del cold
        post_restore={owner:restore(owner) for owner in owners}
        trials={name:probe(name) for name in IDENTITY_PROBE_POLICY['measurement_trials']}
        comparisons={}
        for label,(left,right) in IDENTITY_PROBE_POLICY['comparisons'].items():
            a,b=trials[left],trials[right]
            for name in FEATURES:close(b['features'][name],a['features'][name],amp=amp)
            for name in a['gradients']:close(b['gradients'][name],a['gradients'][name],gradient=True,amp=amp)
            compare(b['rng'],a['rng'],exact=True)
            comparisons[label]=dict(trials=[left,right],rng_exact=True,
                features={n:tensor_evidence(b['features'][n],a['features'][n],**forward) for n in FEATURES},
                gradients={n:tensor_evidence(b['gradients'][n],a['gradients'][n],**gradient) for n in a['gradients']},
                post_forward_state=post_forward_state(b['state'],a['state'],inventory,IDENTITY_POLICY))
        # Raw ratios independently enforce the SAME bounds used by close().
        if any(e['max_tolerance_ratio']>1 for c in comparisons.values() for kind in ('features','gradients') for e in c[kind].values()):
            raise ValueError('Native identity feature/gradient exceeds unchanged bound')
        evidence=dict(policy=copy.deepcopy(IDENTITY_PROBE_POLICY),optimizer_steps=0,retries=0,
            local_events=len(values[0]),warmup=warmup,post_warmup_restore=post_restore,
            trials=[trials[name]['checks'] for name in IDENTITY_PROBE_POLICY['measurement_trials']],
            cold_features=cold_features,comparisons=comparisons)
    finally:
        for h in handles:h.remove()
    return dict(passed=True,amp=amp,native_pipeline=trials['modes_a']['checks']['native_pipeline'],
        initial_state_exact=True,copied_state_exact=True,identity_probe=evidence,
        post_forward_state=comparisons['native_vs_modes']['post_forward_state'],rng_exact=True,
        nonzero_state=True,native_gradients=True,feature_points=['H8','class_0','class_1','z'],
        compares_logits=False,common_z_probe=True)

class OracleHead(MultiModeHead):
    def forward(self,z):
        with torch.autocast(z.device.type,enabled=False):
            return oracles.logits(z.float(),self.prototypes,self.class_bias,self.raw_scale)

def active_parity(arm,device,rank,world,*,amp=False):
    fast,_,_,_=R.fresh(arm,device,world,trim=False);R.seed_everything(84);activate(fast)
    slow=copy.deepcopy(fast)
    if arm=='modes':slow.mod.fc.__class__=OracleHead
    # Only StateMessage.training selects checkpointing; it has no dropout/BN.
    for state in state_branches(slow):state.eval()
    values,y=R.tensors(R.split_batch(R.fixed_batch(4,3),rank,world),device);rows=[]
    for base in (slow,fast):
        base.train()
        if base is slow:
            for state in state_branches(base):state.eval()
        base.zero_grad(set_to_none=True);R.seed_everything(75+rank)
        with model_precision(base,device,training=amp):pred=base(*values);loss=F.cross_entropy(pred.float(),y)
        loss.backward();rows.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
    close(rows[0][0],rows[1][0],amp=amp)
    for n,p in rows[1][1].items():
        if p is None or not torch.isfinite(p).all() or not p.count_nonzero():raise ValueError('Missing/zero active gradient: '+n)
        if n=='mod.fc.prototypes' and not (p.norm(dim=-1)>0).all():raise ValueError('A prototype lost its active gradient')
        close(p,rows[0][1][n],gradient=True,amp=amp)
    if fast._state_pair_cache.stem is not None or fast.mod.pair_embed._trimmed_mask is not None:raise ValueError('Leaked native cache')
    return dict(passed=True,amp=amp,gradients=len(rows[1][1]),checkpoint_backward=True,
        dense_active_reference=True,source_gradients=True)

def learning(arm,device,rank,world):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    before={n:p.detach().clone() for n,p in base.named_parameters() if head_key(n)}
    history=[];successes=0;initial_scale=scaler.get_scale();initial_lookahead=opt.step_counter
    for attempt in range(32):
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,7+attempt%3),rank,world),device)
        result=R.step(base,model,opt,scaler,values,y,attempt,world)
        history.append(dict(attempt=attempt+1,**{k:v for k,v in result.items() if k not in ('precision','mechanism')}))
        successes+=1-result['skipped']
        if successes==16:break
    if successes!=16:raise ValueError('Sixteen Ranger updates did not settle within 32 attempts')
    changes={n:float((p.detach()-before[n]).norm()) for n,p in base.named_parameters() if n in before}
    directions=[]
    if arm=='modes':
        if not all(v>0 for v in changes.values()):raise ValueError('Head parameter did not learn')
        delta=direction(base.mod.fc.prototypes.detach())[0]-direction(before['mod.fc.prototypes'])[0]
        directions=delta.norm(dim=-1).cpu().tolist()
        if not (delta.norm(dim=-1)>0).all():raise ValueError('Some prototype directions failed to move')
    return base,model,opt,scaler,dict(passed=True,successful_updates=successes,attempts=len(history),
        skips=len(history)-successes,history=history,initial_scale=initial_scale,
        initial_lookahead=initial_lookahead,lookahead_crossed=True,changes=changes,direction_changes=directions)

def boundaries(device,rank,world,*,amp=False):
    base,_,_,_=R.fresh('modes',device,world,trim=False);R.seed_everything(181);activate(base)
    base.eval();shapes=[1,2,3,17,65,97,128]
    with torch.no_grad(),model_precision(base,device,training=amp):
        for n in shapes:
            values,_=R.tensors(R.fixed_batch(2,n),device)
            if n>1:values[3][1,0,1:]=False
            if not base(*values).isfinite().all():raise ValueError('Nonfinite boundary shape')
        values,_=R.tensors(R.fixed_batch(3,7),device);expected=base(*values)
        perm=torch.tensor([4,1,6,0,3,2,5],device=device)
        close(base(*(v[:,:,perm] for v in values)),expected,amp=amp)
        close(base(*(v[:1] for v in values)),expected[:1],amp=amp)
    base.train();other=copy.deepcopy(base);rows=[]
    for state in state_branches(other):state.eval()
    values,_=R.tensors(R.fixed_batch(2,65),device)
    for target in (other,base):
        R.seed_everything(932+rank);target.zero_grad(set_to_none=True)
        with model_precision(target,device,training=amp):pred=target(*values);loss=pred.float().square().mean()
        loss.backward();rows.append((pred.detach(),{n:p.grad for n,p in target.named_parameters()}))
    close(rows[0][0],rows[1][0],amp=amp)
    for n,p in rows[1][1].items():close(p,rows[0][1][n],gradient=True,amp=amp)
    return dict(passed=True,amp=amp,shapes=shapes,checkpoint_particles=65,
        gradients=len(rows[1][1]),particle_permutation=True,event_isolation=True)


def distributed(arm,device,rank,world):
    if world!=2:raise ValueError('Actual two-rank admission required')
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    # Same activation on both ranks BEFORE forming the reference state.
    R.seed_everything(155);activate(base);dropout_off(base)
    R.seed_everything(101);reference=build_model(arm,trim=False).to(device)
    reference.load_state_dict(base.state_dict());dropout_off(reference);reference.train()
    batch=R.fixed_batch(8,13);values,y=R.tensors(batch,device)
    with model_precision(reference,device,training=False):
        expected=reference(*values);F.cross_entropy(expected,y).backward()
    values,y=R.tensors(R.split_batch(batch,rank,world),device);base.train()
    with model_precision(base,device,training=False):actual=model(*values);F.cross_entropy(actual,y).backward()
    close(actual,expected[rank*4:(rank+1)*4],ddp=True)
    for n,p in base.named_parameters():close(p.grad,dict(reference.named_parameters())[n].grad,gradient=True,ddp=True)
    for n in (1,1 if rank==0 else 9):
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,n),rank,world),device)
        R.step(base,model,opt,scaler,values,y,0,world,amp=False)
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in base.parameters()):
            raise ValueError('Degenerate rank lost graph connectivity')
    return dict(passed=True,world_size=world,global_events=8,fp32=True,dropout=False,
        one_particle=True,unequal_lengths=True,find_unused_parameters=False)



def rejection(arm,device,rank,world):
    for kind in ('empty_input','nonfinite'):
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        values,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
        if rank==0:
            if kind=='empty_input':values[-1][0]=False
            else:
                with torch.no_grad():next(base.parameters()).view(-1)[0]=float('inf')
        rejected=False
        try:R.step(base,model,opt,scaler,values,y,0,world)
        except (ValueError,FloatingPointError):rejected=True
        if not R.agree(rejected,device,world):raise ValueError('Failure not coherently rejected')
    if arm=='modes':
        for bad in ('zero','nonfinite'):
            base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
            values,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
            if rank==0:
                with torch.no_grad():base.mod.fc.prototypes[0,0].fill_(0. if bad=='zero' else float('nan'))
            rejected=False
            try:R.step(base,model,opt,scaler,values,y,0,world)
            except FloatingPointError:rejected=True
            if not R.agree(rejected,device,world):raise ValueError('Degenerate head was not coherently rejected')
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    values,y=R.tensors(R.split_batch(R.fixed_batch(8,7),rank,world),device)
    # A deliberately rank-local overflow AFTER reduction tests the coordinator,
    # not just the fact ordinary DDP broadcasts an Inf through its gradient sum.
    settled=0
    for calibration in range(32):
        row=R.step(base,model,opt,scaler,values,y,calibration,world)
        settled=settled+1 if not row['skipped'] else 0
        if settled==2:break
    if settled!=2:raise ValueError('Controlled overflow probe did not settle')
    saved=copy.deepcopy(opt.state_dict());params=[p.detach().clone() for p in base.parameters()]
    opt.zero_grad(set_to_none=True)
    with model_precision(base,device,training=True):loss=F.cross_entropy(model(*values).float(),y)
    scaler.scale(loss).backward();scaler.unscale_(opt)
    if rank==0:next(p for p in base.parameters() if p.grad is not None).grad.view(-1)[0]=float('inf')
    skipped=R.optimizer_step(opt,scaler,list(base.parameters()),device,world)
    if skipped!=1:raise ValueError('Controlled overflow did not skip')
    compare(opt.state_dict(),saved,exact=True)
    for a,b in zip(base.parameters(),params):compare(a,b,exact=True)
    result=R.step(base,model,opt,scaler,values,y,2,world)
    if result['skipped']:raise ValueError('Finite update after controlled skip failed')
    rejected=False
    try:R.all_call(lambda:(_ for _ in ()).throw(OSError('fixture')) if rank==0 else None,world)
    except RuntimeError:rejected=True
    if not R.agree(rejected,device,world):raise ValueError('Rank-local I/O not propagated')
    old=R.STOP
    try:
        R.STOP=rank==0
        if not R.stopping(device,world):raise ValueError('Stop not coordinated')
    finally:R.STOP=old
    return dict(passed=True,empty_input=True,nonfinite=True,rank_local_io=True,stop=True,degenerate_head=arm=='modes',
        overflow=dict(tested=True,passed=True,successful_after=True,rank_local=True))
