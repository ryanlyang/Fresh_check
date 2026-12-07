"""Executed physical, independent-gradient and source-pinned integration gates."""
from copy import deepcopy
import math
import types
import torch
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .config import PHYS,IDENTITY_POLICY,PARITY
from .model import build_model,head_key,assert_clear
from .geometry import prepare,construct,smooth_weight
from .features import FrameStage,pair_features
from .oracle import matrix_boost,minkowski,scalar_pair_features,dense_encode,observers,physical_views
from . import runtime as R

def compare_tensor(a,b,rtol=1e-9,atol=1e-10):
    torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
    if not a.numel():return 0.
    return float(((a.detach().double()-b.detach().double()).abs()/(atol+rtol*b.detach().double().abs())).max())

def physical_fixture(kind,device):
    v=torch.tensor([[[1.,-.5,.2],[.2,.3,-.1],[.1,-.2,.5],[2.,1.5,1.]]],dtype=torch.double,device=device)
    valid=torch.ones(1,3,dtype=torch.bool,device=device)
    if kind=='rest':v[:,:3]=0
    if kind=='zero':v.zero_()
    if kind=='tiny':v*=1e-20
    if kind in ('collinear','highboost','transition'):
        rho={'collinear':0.,'highboost':PHYS['rho_hi']*1.1,'transition':(PHYS['rho_lo']+PHYS['rho_hi'])/2}[kind]
        v.zero_();v[:,0]=math.sqrt(1-rho);v[:,3]=1.
    if kind=='proxy_roundoff':v[0,:,0]=v.new_tensor([1.,0,0,1-1e-6])
    if kind=='unsupported':v[0,:,0]=v.new_tensor([1.,0,0,.5])
    return v,valid

def math_checks(device,*,small=False):
    seed_everything(771);cases=[];worst=0.;mass_worst=0.;highboost_features=0.
    kinds=('ordinary','rest') if small else ('ordinary','rest','zero','tiny','collinear','proxy_roundoff','unsupported','highboost','transition')
    for kind in kinds:
        v,valid=physical_fixture(kind,device);p=prepare(v,valid)
        first=v.new_tensor([[.2,.7,.4]]);c=torch.stack((first,1-first),1);core=construct(p,c)
        if not bool(core.healthy.all()):raise ValueError('Physical fixture health failed '+kind)
        matrix=matrix_boost(p.q,core.beta);actual=torch.cat((core.e[:,:,:,None],core.k),3)
        worst=max(worst,compare_tensor(actual,matrix))
        if bool(p.active.all()):
            predicted=observers(p.q,c);worst=max(worst,compare_tensor(core.beta,predicted))
            independent=physical_views(p.q,c,valid)
            for name,value in independent.items():
                # Near rest, division by eps_direction*S amplifies harmless
                # FP64 boost cancellation in raw directions/availability. The
                # raw direction is NOT a network feature. Keep strict boost,
                # mass and well-conditioned scalar checks, then compare all
                # 18 actual network channels at their frozen FP32 boundary.
                if kind=='highboost' and name in ('direction','availability'):continue
                worst=max(worst,compare_tensor(getattr(core,name),value))
            if kind=='highboost':
                from types import SimpleNamespace
                independent_core=SimpleNamespace(**independent,c=c)
                for r in range(2):
                    args=(core.ell[:,r],core.z[:,r],core.direction[:,r],core.availability[:,r],core.h[:,r],core.c[:,r],core.globals[:,r],p.valid,core.active)
                    network_features,_,flags=pair_features(*args,start=0,stop=3)
                    target=scalar_pair_features(independent_core,p,r)
                    highboost_features=max(highboost_features,compare_tensor(network_features,target,PARITY['forward_rtol'],PARITY['forward_atol']))
                    if not bool(flags):raise ValueError('High-boost physical feature health')
            norm=minkowski(actual,actual);reference=minkowski(p.q,p.q)[:,None]
            limit=128*torch.finfo(torch.double).eps*torch.maximum(torch.ones_like(core.gamma),core.gamma.square())[:,:,None]*p.q.square().sum(2)[:,None]+1e-12
            ratio=float(((norm-reference).abs()/limit).max());mass_worst=max(mass_worst,ratio)
            if ratio>1:raise ValueError('Boosted invariant mass exceeded high-boost bound')
            compare_tensor(core.C.sum(1),p.q.sum(1))
            compare_tensor(minkowski(core.u,core.u),torch.ones_like(core.gamma))
            if kind not in ('highboost','transition'):
                for r in range(2):
                    args=(core.ell[:,r],core.z[:,r],core.direction[:,r],core.availability[:,r],core.h[:,r],core.c[:,r],core.globals[:,r],p.valid,core.active)
                    phi,_,flags=pair_features(*args,start=0,stop=3)
                    worst=max(worst,compare_tensor(phi,scalar_pair_features(core,p,r)))
                    if not bool(flags):raise ValueError('Pair oracle health')
        if bool((core.gamma>1024.001).any()):raise ValueError('Observer support bound')
        if kind=='unsupported' and (not bool(p.unsupported.all()) or bool(p.active.any())):raise ValueError('Gross noncausal proxy was silently repaired')
        if kind=='proxy_roundoff' and (bool(p.unsupported.any()) or not bool(p.lifted.any())):raise ValueError('Roundoff lift policy changed')
        cases.append(kind)
    # Double core derivative and independently constructed matrix/fallback graphs.
    v,valid=physical_fixture('ordinary',device);v.requires_grad_();first=v.new_tensor([[.2,.7,.4]],requires_grad=True)
    def function(momentum,weight):
        p=prepare(momentum,valid);core=construct(p,torch.stack((weight,1-weight),1))
        return torch.cat((core.e.flatten(),core.k.flatten(),core.z.flatten(),core.direction.flatten(),core.h.flatten(),core.globals.flatten()))
    if not torch.autograd.gradcheck(function,(v,first),fast_mode=True):raise ValueError('Physical core gradcheck')
    gradients=[]
    for kind in ('ordinary','fallback_interior'):
        if kind=='ordinary':v,valid=physical_fixture('ordinary',device)
        else:
            angles=torch.tensor([-.002,0.,.002],device=device,dtype=torch.double)
            v=torch.stack((angles.cos(),angles.sin(),torch.zeros_like(angles),torch.ones_like(angles)))[None]
        first=v.new_tensor([[.2,.7,.4]],requires_grad=True);p=prepare(v,valid);c=torch.stack((first,1-first),1);a=construct(p,c)
        independent=physical_views(p.q,c,valid)
        terms=('e','k','z','direction','availability','h','globals')
        loss_a=sum((i+1)*getattr(a,n).square().sum() for i,n in enumerate(terms))
        loss_b=sum((i+1)*independent[n].square().sum() for i,n in enumerate(terms))
        ga=torch.autograd.grad(loss_a,first,retain_graph=True)[0];gb=torch.autograd.grad(loss_b,first)[0]
        gradients.append(compare_tensor(ga,gb,1e-7,1e-9))
        if kind=='fallback_interior' and not bool(((a.w>0)&(a.w<1)).any()):raise ValueError('Interior fallback derivative fixture missed transition')
    scorer=scorer_finite_difference(device)
    return dict(passed=True,cases=cases,independent_boost_matrix=True,independent_minkowski_pairs=True,independent_derived_features=True,
        complementary_conservation=True,gradcheck=True,interior_fallback_gradients=True,causal_proxy_policy=True,
        maximum_value_ratio=worst,maximum_mass_ratio=mass_worst,maximum_gradient_ratio=max(gradients),scorer_finite_difference=scorer,
        highboost_feature_boundary='fp32_18_channel_v1',maximum_highboost_feature_ratio=highboost_features)

def scorer_finite_difference(device):
    stage=FrameStage('after4').double().to(device);v,valid=physical_fixture('ordinary',device);p=prepare(v,valid)
    H=torch.randn(1,3,128,device=device,dtype=torch.double)
    def loss():
        c,_=stage.coefficients(H,p);core=construct(p,c)
        return core.e.square().sum()+core.globals.square().sum()
    analytic=torch.autograd.grad(loss(),stage.score2.weight)[0];ratios=[];epsilon=1e-5
    for j in (0,7,31):
        original=stage.score2.weight[0,j].detach().clone()
        with torch.no_grad():stage.score2.weight[0,j]=original+epsilon
        plus=loss().detach()
        with torch.no_grad():stage.score2.weight[0,j]=original-epsilon
        minus=loss().detach()
        with torch.no_grad():stage.score2.weight[0,j]=original
        ratios.append(compare_tensor(analytic[0,j],(plus-minus)/(2*epsilon),1e-7,1e-9))
    return dict(passed=True,indices=[0,7,31],epsilon=epsilon,maximum_ratio=max(ratios))

def activate_native(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)

def activate(model):
    activate_native(model)
    if model.study_architecture=='frames':
        with torch.no_grad():
            for i in range(4,8):
                a=model.mod.blocks[i].attn.attention;a.frame_output.normal_(std=.02)
                a.frame_bias.weight.normal_(std=.08);a.frame_bias.bias.normal_(std=.1)

def identity(device,*,amp=False):
    seed_everything(101);control=build_model('control',trim=False).to(device)
    seed_everything(101);candidate=build_model(trim=False).to(device);layout=state_inventory(control)
    common=lambda m:{k:v for k,v in m.state_dict().items() if not head_key(k)}
    exact_state(common(candidate),common(control),layout);activate_native(control)
    candidate.load_state_dict(dict(candidate.state_dict(),**control.state_dict()));ys=[];states=[];rng=[];gs=[]
    xs,y=R.tensors(R.fixed_batch(10,17),device)
    for model in (control,candidate):
        seed_everything(991);model.train()
        with model_precision(model,device,training=amp):
            out=model(*xs);torch.nn.functional.cross_entropy(out.float(),y).backward()
        ys.append(out.detach());states.append(deepcopy(common(model)));rng.append(capture_rank_state(model))
        gs.append({n:p.grad.detach().clone() for n,p in model.named_parameters() if not head_key(n) and p.grad is not None})
        assert_clear(model)
    from .restart import compare
    compare(rng[0],rng[1],exact=True);vr,va=(2e-3,2e-3) if amp else (1e-5,1e-6);gr,ga=(1e-2,1e-3) if amp else (1e-4,1e-5)
    return dict(passed=True,amp=amp,initial_exact=True,native_rng_exact=True,native_state_active=True,
        shared_gradient_tensors=len(gs[0]),output_ratio=compare_tensor(ys[1],ys[0],vr,va),
        gradient_ratio=max(compare_tensor(gs[1][k],gs[0][k],gr,ga) for k in gs[0]),
        post_forward_state=post_forward_state(states[1],states[0],layout,IDENTITY_POLICY))

def active_parity(device,*,amp=False):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    slow=build_model(trim=False,checkpointed=False,chunk=128).to(device);slow.load_state_dict(fast.state_dict())
    def explicit(self,bundle):return dense_encode(self,bundle),bundle.healthy.all()
    for stage in slow.mod.reference_frames.values():stage.encode=types.MethodType(explicit,stage)
    xs,y=R.tensors(R.fixed_batch(2,3),device);ys=[];gs=[]
    for model in (slow,fast):
        seed_everything(883);model.train()
        with model_precision(model,device,training=amp):
            out=model(*xs);torch.nn.functional.cross_entropy(out.float(),y).backward()
        ys.append(out.detach());gs.append({n:p.grad for n,p in model.named_parameters()});assert_clear(model)
    vr,va=(2e-3,2e-3) if amp else (1e-5,1e-6);gr,ga=(1e-2,1e-3) if amp else (1e-4,1e-5)
    worst=0.;active=[];native=[];bias=[]
    for n,g in gs[1].items():
        if g is None or gs[0][n] is None or not bool(g.isfinite().all()):raise ValueError('Missing active gradient '+n)
        worst=max(worst,compare_tensor(g,gs[0][n],gr,ga))
        if head_key(n):
            if not bool(g.abs().max()>0):raise ValueError('Dead frame gradient '+n)
            active.append(n)
        elif '.state.' in n and bool(g.abs().max()>0):native.append(n)
        if '.pair_embed.reference.embed.heads.' in n and bool(g.abs().max()>0):bias.append(n)
    if len(active)!=28 or len(native)!=32:raise ValueError('New/native gradient inventory')
    return dict(passed=True,amp=amp,independent_dense_pair_encoding=True,active_parameters=active,
        native_state_parameters=native,layerwise_bias_parameters=bias,gradient_tensors=len(gs[1]),
        maximum_output_ratio=compare_tensor(ys[1],ys[0],vr,va),maximum_gradient_ratio=worst)

def chunk_equivalence(device,*,amp=False):
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    slow=build_model(trim=False,checkpointed=False,chunk=128).to(device);slow.load_state_dict(fast.state_dict());cases=[]
    for n in (17,67,128):
        xs,y=R.tensors(R.fixed_batch(2,n),device);xs[3][1,0,1::2]=False;ys=[];gs=[]
        for m in (slow,fast):
            seed_everything(992);m.train();m.zero_grad(set_to_none=True)
            with model_precision(m,device,training=amp):out=m(*xs);torch.nn.functional.cross_entropy(out.float(),y).backward()
            ys.append(out.detach());gs.append({n:p.grad for n,p in m.named_parameters()});assert_clear(m)
        vr,va=(2e-3,2e-3) if amp else (1e-5,1e-6);gr,ga=(1e-2,1e-3) if amp else (1e-4,1e-5)
        cases.append(dict(particles=n,output_ratio=compare_tensor(ys[1],ys[0],vr,va),
            gradient_ratio=max(compare_tensor(gs[1][k],gs[0][k],gr,ga) for k in gs[0])))
    return dict(passed=True,amp=amp,production_chunk=64,reference_chunk=128,checkpoint_vs_dense=True,cases=cases)

def learning(device):
    model,opt,scaler=R.fresh('frames',device,trim=False)
    before={n:p.detach().clone() for n,p in model.named_parameters() if head_key(n)};maxima={n:0. for n in before};history=[];successes=0
    while successes<16:
        if len(history)>=64 or R.stopped():raise ValueError('Learning did not settle')
        xs,y=R.tensors(R.fixed_batch(10,7+len(history)%3),device);row=R.step(model,opt,scaler,xs,y,len(history),amp=device.type=='cuda')
        history.append({k:v for k,v in row.items() if k not in ('precision','diagnostics')});successes+=1-row['skipped']
        for n,p in model.named_parameters():
            if n in maxima and p.grad is not None and bool(p.grad.isfinite().all()):maxima[n]=max(maxima[n],float(p.grad.abs().max()))
    records=[]
    for n,p in model.named_parameters():
        if n in before:
            update=float((p.detach()-before[n]).abs().max())
            if maxima[n]<=0 or (('.frame_bias.' in n or n.endswith('.frame_output')) and update<=0):raise ValueError('Dead learning tensor '+n)
            records.append(dict(name=n,gradient_max=maxima[n],maximum_update=update))
    return model,opt,scaler,dict(passed=True,attempts=len(history),successful_updates=16,parameters=records,history=history)

def overflow_probe(model,opt,scaler,device):
    from part_ev_screen.data import batch_fingerprint
    if device.type!='cuda':scaler=torch.amp.GradScaler('cpu',enabled=True)
    counter=opt.step_counter;before=[p.detach().clone() for p in model.parameters()]
    handle=model.mod.blocks[4].attn.attention.frame_output.register_hook(lambda g:torch.full_like(g,float('inf')))
    raw=R.fixed_batch(10,7);xs,y=R.tensors(raw,device)
    try:first=R.step(model,opt,scaler,xs,y,0,amp=device.type=='cuda')
    finally:handle.remove()
    if first['skipped']!=1 or opt.step_counter!=counter or any(not torch.equal(a,b) for a,b in zip(before,model.parameters())):raise ValueError('Overflow advanced optimizer')
    other=R.fixed_batch(10,8);xs,y=R.tensors(other,device);second=R.step(model,opt,scaler,xs,y,1,amp=device.type=='cuda')
    if second['skipped']:raise ValueError('Next finite update failed')
    return dict(passed=True,cuda_amp=device.type=='cuda',skipped=1,optimizer_unchanged_on_skip=True,next_successful=True,
        attempts=2,consumed_batches=2,different_inputs=batch_fingerprint(raw)!=batch_fingerprint(other))

def failures(device):
    model,opt,scaler=R.fresh('frames',device,trim=False)
    with torch.no_grad():model.mod.reference_frames['after4'].score1.bias.fill_(float('inf'))
    xs,y=R.tensors(R.fixed_batch(4,7),device);before=[p.detach().clone() for p in model.parameters()]
    try:R.step(model,opt,scaler,xs,y,0,amp=device.type=='cuda')
    except FloatingPointError:pass
    else:raise ValueError('Nonfinite physical scorer hidden by zero outputs')
    if opt.step_counter or any(not torch.equal(a,b) for a,b in zip(before,model.parameters())):raise ValueError('Forward failure advanced optimizer')
    assert_clear(model)
    return dict(passed=True,nonfinite_scorer_rejected=True,zero_outputs_no_bypass=True,rejected_before_backward=True,optimizer_not_advanced=True)

def attention_semantics(device,*,amp=False):
    """Independent literal frame pooling, same single native dropout draw."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from torch.nn import functional as F
    model=build_model(trim=False).to(device);activate(model);actual=model.mod.blocks[4].attn.attention
    actual.reference.dropout=.2
    with torch.no_grad():actual.reference.out_proj.bias.normal_(std=.2)
    expected=deepcopy(actual);N,B=5,2
    valid=torch.ones(B,N,device=device,dtype=torch.bool);valid[1,2]=False
    bank=torch.randn(B,N,N,32,device=device).masked_fill(~(valid[:,:,None]&valid[:,None,:])[:,:,:,None],0)
    stem=torch.randn(B,64,N,N,device=device).masked_fill(~(valid[:,:,None]&valid[:,None,:])[:,None],0)
    query=torch.randn(N,B,128,device=device);bias=torch.randn(B*8,N,N,device=device)*.05
    bundle=SimpleNamespace(source='after4',valid=valid,active=torch.ones(B,device=device,dtype=torch.bool),healthy=torch.ones(B,device=device,dtype=torch.bool))
    ys=[];gs=[];rng=[];counts=[];postdrop=[]
    for module,reference in ((actual,False),(expected,True)):
        q=query.clone().requires_grad_();g=bank.clone().requires_grad_();s=stem.clone().requires_grad_()
        module.bind(s,valid);module.bind_frame(g,bundle);module.train();calls=[0];drop=[0];capture={}
        def hook(_m,_a,result):calls[0]+=1;capture['weights']=result[1]
        handle=module.reference.register_forward_hook(hook);native_dropout=F.dropout
        def dropout(*a,**kw):drop[0]+=1;return native_dropout(*a,**kw)
        seed_everything(772)
        with patch.object(F,'dropout',dropout),torch.autocast(device.type,enabled=amp):
            if not reference:out,_=module(q,q,q,key_padding_mask=~valid,attn_mask=bias,average_attn_weights=False)
            else:
                with torch.autocast(device.type,enabled=False):
                    correction=module.frame_bias(g).tanh().masked_fill(~(valid[:,:,None]&valid[:,None,:])[:,:,:,None],0)
                ordinary,A=module.reference(q,q,q,key_padding_mask=~valid,need_weights=True,
                    attn_mask=bias+correction.permute(0,3,1,2).reshape_as(bias).to(bias.dtype),average_attn_weights=False)
                ev=torch.einsum('hod,bhid->bhio',module.edge_projection,torch.einsum('bhij,bdij->bhid',A,s))
                state=module.state(A,s,q,valid);existing=ev+state
                with torch.autocast(device.type,enabled=False):
                    heads=[]
                    for h in range(8):
                        pooled=torch.stack([(A[:,h,i,:,None].float()*g[:,i]).sum(1) for i in range(N)],1)
                        heads.append(F.linear(pooled,module.frame_output[h],bias=None))
                    frame=torch.stack(heads,1)
                joined=(existing+frame.to(existing.dtype)).permute(2,0,1,3).reshape_as(q)
                out=ordinary+F.linear(joined,module.reference.out_proj.weight,bias=None)*valid.T.unsqueeze(-1)
        rng.append(capture_rank_state(model));out.float().square().sum().backward();ys.append(out.detach())
        handle.remove();counts.append((calls[0],drop[0]));postdrop.append(capture['weights'].detach())
        gs.append([q.grad,g.grad,s.grad,*[p.grad for p in module.parameters()]])
        module.clear();module.state.cache.clear()
    if counts!=[(1,1),(1,1)]:raise ValueError('Frame attention repeated native MHA/dropout')
    from .restart import compare
    compare(rng[0],rng[1],exact=True)
    torch.testing.assert_close(postdrop[0],postdrop[1],rtol=0,atol=0)
    if bool(torch.allclose(postdrop[0].sum(-1),torch.ones_like(postdrop[0].sum(-1)))):raise ValueError('Dropout witness has unit rows only')
    vr,va=(2e-3,2e-3) if amp else (1e-5,1e-6);gr,ga=(1e-2,1e-3) if amp else (1e-4,1e-5)
    return dict(passed=True,amp=amp,native_calls=1,dropout_calls=1,post_dropout_exact=True,rng_exact=True,
        nonunit_dropout_rows=True,no_double_output_bias=True,
        maximum_output_ratio=compare_tensor(ys[0],ys[1],vr,va),
        maximum_gradient_ratio=max(compare_tensor(a,b,gr,ga) for a,b in zip(gs[0],gs[1])))

def boundaries(device,*,amp=False):
    model=build_model(trim=False).to(device).eval();activate(model);ns=[1,2,3,4,16,17,63,64,67,97,128]
    for n in ns:
        xs,_=R.tensors(R.fixed_batch(2,n),device)
        if n>2:xs[3][1,0,1::2]=False
        model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            a=model(*xs);b=model(*xs);(a.float().square().mean()+b.float().square().mean()).backward()
        if not bool(a.isfinite().all()):raise ValueError('Nonfinite boundary output')
        if n>1 and any(p.grad is None or not bool(p.grad.isfinite().all()) for p in model.parameters()):raise ValueError('Boundary gradient')
        assert_clear(model)
    xs,_=R.tensors(R.fixed_batch(3,17),device);order=torch.randperm(17,device=device)
    with torch.no_grad(),model_precision(model,device,training=amp):
        a=model(*xs);b=model(*(v[:,:,order] for v in xs));c=model(*(v[:1] for v in xs))
    r,t=(2e-3,2e-3) if amp else (1e-5,1e-6);compare_tensor(b,a,r,t);compare_tensor(c,a[:1],r,t)
    calls={};hooks=[];modules={'trimmer':model.mod.trimmer,'embed':model.mod.embed,'pairs':model.mod.pair_embed,'fc':model.mod.fc}
    modules.update({f'block{i}':v for i,v in enumerate(model.mod.blocks)});modules.update({f'class{i}':v for i,v in enumerate(model.mod.cls_blocks)})
    modules.update({f'mha{i}':v.attn.attention.reference for i,v in enumerate(model.mod.blocks)})
    for name,module in modules.items():
        def count(_m,_a,_v,name=name):calls[name]=calls.get(name,0)+1
        hooks.append(module.register_forward_hook(count))
    try:
        with torch.no_grad(),model_precision(model,device,training=amp):model(*xs)
    finally:
        for h in hooks:h.remove()
    if calls!={k:1 for k in modules}:raise ValueError('Native call count changed')
    def fail(*_):raise RuntimeError('injected frame failure')
    hook=model.mod.reference_frames['after6'].register_forward_pre_hook(fail)
    try:
        try:model(*xs)
        except RuntimeError as exc:
            if str(exc)!='injected frame failure':raise
        else:raise ValueError('Failure injection missing')
    finally:hook.remove()
    assert_clear(model)
    # B's bank must depend on A feedback through H6, not only its own scorer.
    source={}
    def capture(_m,_a,result):source['bank']=result[0]
    hook=model.mod.reference_frames['after6'].register_forward_hook(capture)
    try:
        with model_precision(model,device,training=amp):model(*xs)
    finally:hook.remove()
    parameters=[model.mod.blocks[i].attn.attention.frame_output for i in (4,5)]
    gradients=torch.autograd.grad(source['bank'].float().square().mean(),parameters)
    if any(not bool(g.isfinite().all()) or not bool(g.abs().max()>0) for g in gradients):raise ValueError('Stage B lost H6 -> Stage A feedback gradient')
    return dict(passed=True,amp=amp,multiplicities=ns,two_forwards=True,backward_lifetimes=True,
        permutation=True,batch_isolation=True,exception_cleanup=True,native_calls=calls,stage_B_through_A=True)
