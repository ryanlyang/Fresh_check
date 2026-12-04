"""Independent math, active mechanisms and actual Ranger/GradScaler admission."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from . import runtime as R
from .config import PARITY,IDENTITY_POLICY
from .decoder import HypothesisHead
from .model import HypothesisTransformer,head_key,inventory
from .pooling import PairSource,pool,dense_oracle
from .restart import compare,cpu_copy
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision
from part_ev_state_compare.model import state_branches
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state

def close(a,b,*,gradient=False,amp=False):
    prefix='amp_' if amp else ''
    kind='gradient' if gradient else 'forward'
    torch.testing.assert_close(a,b,rtol=PARITY[prefix+kind+'_rtol'],atol=PARITY[prefix+kind+'_atol'])

def activate(base):
    with torch.no_grad():
        for state in state_branches(base):state.output.normal_(std=.02)
        if hasattr(base.mod,'class_hypothesis'):base.mod.class_hypothesis.score_output.weight.normal_(std=.02)

def decoder_oracle(head,hidden,context,valid):
    """Explicit event/class/role/head loop; no production attention/norm helpers."""
    def norm(m,x):return F.layer_norm(x,(128,),m.weight,m.bias,1e-5)
    q=context[:,None,None]+head.class_embedding[None,:,None]+head.role_embedding[None,None]
    hidden=hidden.masked_fill(~valid[...,None],0)
    for stage in head.stages:
        rows=[];prob_rows=[]
        for event in range(len(q)):
            src=norm(stage.source_norm,hidden[event])
            k=F.linear(src,stage.key.weight)
            v=F.linear(src,stage.value.weight,stage.value.bias)
            classes=[];class_probs=[]
            for c in range(10):
                roles=[];role_probs=[]
                for r in range(2):
                    projected=F.linear(norm(stage.query_norm,q[event,c,r]),stage.query.weight,stage.query.bias)
                    messages=[];probabilities=[]
                    for h in range(8):
                        sl=slice(h*16,(h+1)*16)
                        scores=(k[:,sl]*projected[sl]).sum(-1)/4
                        a=scores.masked_fill(~valid[event],-torch.inf).softmax(-1)
                        messages.append((a[:,None]*v[:,sl]).sum(0));probabilities.append(a)
                    x=q[event,c,r]+F.linear(torch.cat(messages),stage.output.weight,stage.output.bias)
                    x=x+F.linear(F.gelu(F.linear(norm(stage.ffn_norm,x),stage.fc1.weight,stage.fc1.bias)),
                        stage.fc2.weight,stage.fc2.bias)
                    roles.append(x);role_probs.append(torch.stack(probabilities))
                classes.append(torch.stack(roles));class_probs.append(torch.stack(role_probs))
            rows.append(torch.stack(classes));prob_rows.append(torch.stack(class_probs))
        q=torch.stack(rows);a=torch.stack(prob_rows)
    return norm(head.final_norm,q),a[:,:,0],a[:,:,1]

def oracle(device):
    R.seed_everything(81)
    head=HypothesisHead().to(device).double()
    with torch.no_grad():head.score_output.weight.normal_(std=.02)
    h=torch.randn(2,5,128,device=device,dtype=torch.float64,requires_grad=True)
    z=torch.randn(2,128,device=device,dtype=torch.float64,requires_grad=True)
    valid=torch.tensor([[1,0,1,1,0],[1,0,0,0,0]],device=device,dtype=torch.bool)
    actual=head.decode(h,z,valid);expected=decoder_oracle(head,h,z,valid)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    params=(h,z,head.class_embedding,head.role_embedding,
        *head.stages.parameters(),*head.final_norm.parameters())
    ga=torch.autograd.grad(sum(t.square().mean() for t in actual),params,retain_graph=True)
    ge=torch.autograd.grad(sum(t.square().mean() for t in expected),params)
    for a,b in zip(ga,ge):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)
    tensors=[torch.randn(2,5,5,64,device=device,dtype=torch.float64,requires_grad=True),
        torch.randn(2,5,32,device=device,dtype=torch.float64,requires_grad=True),
        torch.randn(2,5,32,device=device,dtype=torch.float64,requires_grad=True),
        torch.randn(32,64,device=device,dtype=torch.float64,requires_grad=True)/8,
        torch.randn(32,32,device=device,dtype=torch.float64,requires_grad=True)/8,
        torch.randn(2,10,8,5,device=device,dtype=torch.float64,requires_grad=True),
        torch.randn(2,10,8,5,device=device,dtype=torch.float64,requires_grad=True)]
    pairs,p,q,edge,value,al,bl=tensors
    a=al.masked_fill(~valid[:,None,None],-torch.inf).softmax(-1)
    b=bl.masked_fill(~valid[:,None,None],-torch.inf).softmax(-1)
    source=PairSource(pairs,p,q,valid)
    reference=dense_oracle(source,a,b,edge,value)
    for chunk,group in ((1,1),(3,2),(64,8)):
        out=pool(source,a,b,edge,value,chunk=chunk,head_group=group,checkpointed=False)
        for x,y in zip(out[:2],reference):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
        ga=torch.autograd.grad(sum(t.square().mean() for t in out[:2]),tensors,retain_graph=True)
        ge=torch.autograd.grad(sum(t.square().mean() for t in reference),tensors,retain_graph=True)
        for x,y in zip(ga,ge):torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-10)
    return dict(passed=True,precision='fp64',decoder=True,pair_pool=True,gradients=True,
        independent_head_loop=True,chunks=[1,3,64],head_groups=[1,2,8])

def initial_identity(device,rank=0,world=1,*,amp=False):
    control,_,_,_=R.fresh('control',device,world,trim=False)
    init_rng=capture_rank_state(control)
    candidate,_,_,_=R.fresh('hypothesis',device,world,trim=False)
    compare(capture_rank_state(candidate),init_rng,exact=True)
    compare(control.state_dict(),{k:v for k,v in candidate.state_dict().items() if not head_key(k)},exact=True)
    layout=state_inventory(control)
    if state_inventory(candidate,layout['tensors'])!=layout:raise ValueError('Shared native registration changed')
    with torch.no_grad():
        for state in state_branches(control):state.output.normal_(std=.02)
    state=candidate.state_dict();state.update(control.state_dict());candidate.load_state_dict(state,strict=True)
    exact_state({k:v for k,v in candidate.state_dict().items() if not head_key(k)},control.state_dict(),layout)
    values,y=R.tensors(R.fixed_batch(8,9),device)
    counts={};handles=[]
    modules={'trimmer':candidate.mod.trimmer,'embedding':candidate.mod.embed,'pairs':candidate.mod.pair_embed,
        'classifier':candidate.mod.fc,**{f'particle_{i}':b for i,b in enumerate(candidate.mod.blocks[:-1])},
        **{f'mha_{i}':b.attn.attention.reference for i,b in enumerate(candidate.mod.blocks)},
        **{f'class_{i}':b for i,b in enumerate(candidate.mod.cls_blocks)}}
    for n,m in modules.items():
        handles.append(m.register_forward_hook(lambda _m,_a,_o,n=n:counts.__setitem__(n,counts.get(n,0)+1)))
    results=[]
    for base in (control,candidate):
        base.train();R.seed_everything(608)
        with model_precision(base,device,training=amp):
            logits=base(*values);loss=F.cross_entropy(logits,y)
        loss.backward()
        results.append((logits,loss,capture_rank_state(base),cpu_copy(base.state_dict()),
            {n:p.grad for n,p in base.named_parameters() if not head_key(n)}))
    for h in handles:h.remove()
    if counts!={n:1 for n in modules}:raise ValueError('Native call count changed: '+str(counts))
    for index in (0,1):close(results[0][index].float(),results[1][index].float(),amp=amp)
    compare(results[0][2],results[1][2],exact=True)
    for n,p in results[0][4].items():close(p,results[1][4][n],gradient=True,amp=amp)
    state_evidence=post_forward_state({k:v for k,v in results[1][3].items() if not head_key(k)},results[0][3],layout,IDENTITY_POLICY)
    return dict(passed=True,native_pipeline=counts,rng_exact=True,base_state_initial_exact=True,
        post_forward_state=state_evidence,
        backbone_gradients=len(results[0][4]),nonzero_state=True,amp=amp)

def source_identity(device,*,amp=False):
    """Observe an unchanged native model, not this adapter's recomputation."""
    control,_,_,_=R.fresh('control',device,1,trim=False);activate(control)
    candidate,_,_,_=R.fresh('hypothesis',device,1,trim=False)
    saved=candidate.state_dict();saved.update(control.state_dict());candidate.load_state_dict(saved)
    state=state_branches(control)[-1];observed={};handles=[]
    for name,module in [('receiver',state.receiver),('sender',state.sender),
                        ('hidden',control.mod.blocks[-1]),('context',control.mod.norm)]:
        handles.append(module.register_forward_hook(lambda _m,_a,out,n=name:observed.__setitem__(n,out.detach().clone())))
    handles.append(state.edge.register_forward_pre_hook(lambda _m,args:observed.__setitem__('pairs',args[0].detach().clone())))
    values,_=R.tensors(R.fixed_batch(3,9),device)
    try:
        control.eval();candidate.eval()
        with torch.no_grad(),model_precision(control,device,training=amp):control(*values)
        with torch.no_grad(),model_precision(candidate,device,training=amp):
            _,details=candidate.mod.forward_details(values[1],values[2],values[3])
        context,hidden,source=details[:3]
        for name,tensor in [('receiver',source.receiver),('sender',source.sender),('pairs',source.pairs),
            ('hidden',hidden),('context',context[None])]:close(tensor,observed[name],amp=amp)
        if candidate._state_pair_cache.stem is not None:raise ValueError('Explicit-source cache leaked')
    finally:
        for handle in handles:handle.remove()
    return dict(passed=True,amp=amp,independent_native_observation=True,
        fields=sorted(observed),source='entering_last_particle_attention_not_H8')

def boundaries(device,*,amp=False):
    """Active checkpoint gradients crossing 64 receivers, plus structural cases."""
    fast,_,_,_=R.fresh('hypothesis',device,1,trim=False);activate(fast)
    slow=copy.deepcopy(fast);slow.mod.hypothesis_checkpointed=False
    values,_=R.tensors(R.fixed_batch(2,65),device);records=[]
    for base in (slow,fast):
        base.train();R.seed_everything(73)
        with model_precision(base,device,training=amp):pred=base(*values);loss=pred.float().square().mean()
        loss.backward();records.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
    close(records[0][0],records[1][0],amp=amp)
    for n,p in records[0][1].items():close(p,records[1][1][n],gradient=True,amp=amp)
    fast.zero_grad(set_to_none=True);fast.eval()
    with torch.no_grad(),model_precision(fast,device,training=False):
        for n in (1,2,3,17,65,97,128):
            xs,_=R.tensors(R.fixed_batch(2,n),device)
            if n>1:xs[-1][1,0,1:]=False
            pred=fast(*xs)
            if not pred.isfinite().all():raise ValueError('Nonfinite boundary case')
        xs,_=R.tensors(R.fixed_batch(3,7),device)
        original=fast(*xs);permutation=torch.tensor([4,1,6,0,3,2,5],device=device)
        close(fast(*(x[:,:,permutation] for x in xs)),original)
        close(fast(*(x[:1] for x in xs)),original[:1])
        cls=torch.tensor([2,1,0,4,3,5,7,6,9,8],device=device)
        head=fast.mod.class_hypothesis
        head.class_embedding.copy_(head.class_embedding[cls])
        fast.mod.fc[0].weight.copy_(fast.mod.fc[0].weight[cls]);fast.mod.fc[0].bias.copy_(fast.mod.fc[0].bias[cls])
        close(fast(*xs),original[:,cls])
    return dict(passed=True,amp=amp,checkpoint_particles=65,gradients=len(records[0][1]),
        shapes=[1,2,3,17,65,97,128],particle_permutation=True,class_permutation=True,event_isolation=True)

class DenseTransformer(HypothesisTransformer):
    def pair_pool(self,source,a,b):
        g,z=dense_oracle(source,a,b,self.blocks[-1].attn.attention.state.edge.weight,
            self.class_hypothesis.pair_value.weight)
        return g,z,torch.isfinite(g).all()

def active_parity(arm,device,rank=0,world=1,*,amp=False):
    fast,_,_,_=R.fresh(arm,device,world,trim=False);activate(fast)
    slow=copy.deepcopy(fast)
    if arm=='hypothesis':slow.mod.__class__=DenseTransformer;slow.mod.hypothesis_checkpointed=False
    values,_=R.tensors(R.fixed_batch(8,11),device);records=[]
    for base in (slow,fast):
        base.train();R.seed_everything(75)
        with model_precision(base,device,training=amp):pred=base(*values);loss=pred.float().square().mean()
        loss.backward();records.append((pred.detach(),{n:p.grad for n,p in base.named_parameters()}))
    close(records[1][0],records[0][0],amp=amp)
    for n,p in records[1][1].items():
        if p is None or not torch.isfinite(p).all():raise ValueError('Missing/nonfinite gradient: '+n)
        close(p,records[0][1][n],gradient=True,amp=amp)
    if fast._state_pair_cache.stem is not None:raise ValueError('Leaked pair cache')
    if arm=='hypothesis':
        fast.zero_grad(set_to_none=True);fast.eval()
        with model_precision(fast,device,training=False):
            _,details=fast.mod.forward_details(values[1],values[2],values[3])
            context,hidden,source,*_=details
            for t in (context,hidden,source.receiver,source.sender,source.pairs):t.retain_grad()
            details[-2].square().mean().backward()
        required=['mod.blocks.7.attn.attention.state.'+n+'.weight' for n in ('edge','receiver','sender')]
        required += [n for n in records[1][1] if 'pair_embed.embed.' in n]
        for n in required:
            p=dict(fast.named_parameters())[n]
            if p.grad is None or not p.grad.isfinite().all() or not p.grad.count_nonzero():
                raise ValueError('Correction source disconnected: '+n)
        if any(t.grad is None or not t.grad.count_nonzero() for t in (context,hidden,source.receiver,source.sender,source.pairs)):
            raise ValueError('Correction intermediate source disconnected')
    return dict(passed=True,gradients=len(records[1][1]),amp=amp,checkpoint_backward=True,
        dense_active_reference=arm=='hypothesis',source_gradients=True)

def learning(arm,device,rank=0,world=1):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    before={n:p.detach().clone() for n,p in base.named_parameters() if head_key(n)}
    initial_scale=scaler.get_scale()
    successes=skips=0;history=[]
    for attempt in range(32):
        values,y=R.tensors(R.fixed_batch(10,7+attempt%5),device)
        y=(y+attempt)%10
        row=R.step(base,model,opt,scaler,values,y,attempt,world)
        history.append(dict(attempt=attempt+1,**{k:v for k,v in row.items() if k!='precision'}))
        skips+=row['skipped'];successes+=1-row['skipped']
        if successes==16:break
    if successes!=16:raise ValueError('Sixteen successful Ranger updates not obtained within 32 attempts')
    changes={}
    if arm=='hypothesis':
        for n,p in base.named_parameters():
            if n not in before:continue
            difference=p.detach()-before[n]
            # LayerNorm affine pairs have a single aggregate activity contract.
            if '.weight' in n and p.ndim==1:continue
            if '.bias' in n and p.ndim==1 and ('norm.' in n):
                weight=n.removesuffix('bias')+'weight'
                w=dict(base.named_parameters())[weight].detach()-before[weight]
                change=(w.square().sum()+difference.square().sum()).sqrt()
            else:change=difference.norm()
            if not torch.isfinite(change) or change==0:raise ValueError('New component did not learn: '+n)
            changes[n]=float(change)
            if n.endswith(('class_embedding','role_embedding')) and not (difference.norm(dim=-1)>0).all():
                raise ValueError('An embedding row did not learn')
        values,_=R.tensors(R.fixed_batch(8,11),device);base.eval()
        with torch.no_grad(),model_precision(base,device,training=False):
            _,details=base.mod.forward_details(values[1],values[2],values[3])
        if not details[-2].abs().max()>0:raise ValueError('Learned correction is inactive')
    return base,model,opt,scaler,dict(passed=True,successful_updates=16,attempts=attempt+1,
        skips=skips,changes=changes,lookahead_crossed=True,history=history,
        initial_lookahead=0,initial_scale=initial_scale)

def rejection(arm,device,rank=0,world=1):
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    values,y=R.tensors(R.fixed_batch(8,7),device);values[-1][0]=False
    try:R.step(base,model,opt,scaler,values,y,0,world)
    except ValueError:pass
    else:raise ValueError('Empty jet not rejected')
    values,y=R.tensors(R.fixed_batch(8,7),device)
    with torch.no_grad():base.mod.fc[0].weight[0,0]=torch.inf
    try:R.step(base,model,opt,scaler,values,y,0,world)
    except FloatingPointError:pass
    else:raise ValueError('Nonfinite model not rejected')
    # A deliberate gradient overflow tests the *real* scaler, not a mock skip.
    overflow=dict(tested=device.type=='cuda',passed=device.type!='cuda')
    if device.type=='cuda':
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        settled=0
        for calibration in range(32):
            row=R.step(base,model,opt,scaler,values,y,calibration,world)
            settled+=1-row['skipped']
            if settled==2:break
        if settled!=2:raise ValueError('Controlled overflow probe could not settle its scaler')
        previous=cpu_copy(base.state_dict());slow=cpu_copy(opt.state_dict());counter=opt.step_counter
        hook=next(base.parameters()).register_hook(lambda g:torch.full_like(g,torch.inf))
        try:row=R.step(base,model,opt,scaler,values,y,2,world)
        finally:hook.remove()
        # BN may update in forward; parameters/optimizer must not.
        for n,p in base.named_parameters():compare(p,previous[n],exact=True,path=n)
        compare(opt.state_dict(),slow,exact=True)
        if row['skipped']!=1 or opt.step_counter!=counter:raise ValueError('Overflow advanced Ranger')
        finite=R.step(base,model,opt,scaler,values,y,3,world)
        if finite['skipped']:raise ValueError('Finite update after controlled overflow failed')
        overflow=dict(tested=True,passed=True,calibration_attempts=calibration+1,
            calibration_successes=settled,controlled_skips=1,successful_after=True)
    return dict(passed=True,empty_input=True,nonfinite=True,overflow=overflow)
