"""Executed independent references, active-route and real Ranger evidence."""
from copy import deepcopy
import math
from pathlib import Path
import torch
from . import oracle,fixtures
from .model import ScalarVectorTransformer,build_model,inventory
from .geometry import dot,norm2,condition
from .norm import scalar_norm,vector_norm
from .config import PARITY

KINDS=('ordinary','zero','null','spacelike','near_null','extreme')

def comparison(actual,reference,rtol,atol):
    a=actual.detach().double().flatten();b=reference.detach().double().flatten()
    if not bool(torch.isfinite(a).all()&torch.isfinite(b).all()):raise ValueError('Nonfinite independent comparison')
    ratio=(a-b).abs()/(atol+rtol*b.abs());i=int(ratio.argmax())
    row=dict(actual=float(a[i]),reference=float(b[i]),maximum_error=float((a-b).abs().max()),
             maximum_tolerance_ratio=float(ratio[i]),rtol=rtol,atol=atol,elements=a.numel())
    if row['maximum_tolerance_ratio']>1:raise ValueError('Independent reference bound: '+str(row))
    return row

def _reference_case(n,kind):
    model=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(1,n)
    if kind=='zero':p.zero_()
    if kind=='null':p[...,0]=p[...,1];p[...,2:]=0
    if kind=='spacelike':p[...,0]=0
    if kind=='near_null':p[...,0]=1e8;p[...,1]=1e8*(1-1e-12);p[...,2:]=1e-4
    if kind=='extreme':p=p*1e30
    x.requires_grad_();p.requires_grad_();xr=x.detach().clone().requires_grad_();pr=p.detach().clone().requires_grad_()
    # Input conditioning uses FP64 on both sides, including genuine extreme input tests.
    params={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    states=[];handles=[block.register_forward_hook(lambda _m,_a,result:states.append(result)) for block in model.blocks]
    try:actual=model.forward_core(x,p,m)
    finally:
        for handle in handles:handle.remove()
    reference,reference_states=oracle.forward(xr,pr,m,params,heads=2,depth=2,return_states=True)
    intermediates=[dict(scalar=comparison(s,rs,1e-8,1e-10),vector=comparison(v,rv,1e-8,1e-10))
                   for (s,v),(rs,rv) in zip(states,reference_states)]
    value=comparison(actual,reference,1e-8,1e-10)
    weights=torch.arange(1,11,dtype=torch.float64)[None]/10
    actual_grads=torch.autograd.grad((actual*weights).sum(),(*model.parameters(),x,p))
    reference_grads=torch.autograd.grad((reference*weights).sum(),(*params.values(),xr,pr))
    gradients={name:comparison(a,b,1e-7,1e-9) for name,a,b in zip(params,actual_grads,reference_grads)}
    return dict(n=n,kind=kind,value=value,gradients=gradients,intermediates=intermediates,
                input_gradients={name:comparison(a,b,1e-7,1e-9) for name,a,b in zip(('ordinary','momentum'),actual_grads[-2:],reference_grads[-2:])},
                actual_logits=actual.detach().tolist(),reference_logits=reference.detach().tolist())

def transformation_checks():
    model=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(2,3);metric=torch.diag(p.new_tensor([1,-1,-1,-1]));rows=[]
    baseline=model.forward_core(x,p,m,return_states=True)
    for rapidity in (-2.,-.4,0.,1.1,2.):
        lam=fixtures.lorentz(rapidity);u=lam@model.observer;z=lam@model.beam
        identity=comparison(lam.T@metric@lam,metric,1e-8,1e-10)
        changed=model.forward_core(x,p@lam.T,m,references=(u,z),return_states=True)
        rows.append(dict(rapidity=rapidity,metric=identity,
            logits=comparison(changed[0],baseline[0],1e-8,1e-10),
            scalar=comparison(changed[1],baseline[1],1e-8,1e-10),
            vector=comparison(changed[2],baseline[2]@lam.T,1e-8,1e-10),
            scale=comparison(changed[4],baseline[4],1e-8,1e-10)))
    fixed=model.forward_core(x,p@fixtures.lorentz(1.1).T,m)
    difference=float((fixed-baseline[0]).detach().abs().max())
    if difference<=1e-5:raise ValueError('Fixed-reference boost incorrectly assumed invariant')
    return dict(cases=rows,fixed_reference_boost_difference=difference,
                claim='formal joint transformation only; not physical detector-record invariance')

def numerical_derivatives():
    g=torch.Generator().manual_seed(88)
    a=torch.randn(2,4,generator=g,dtype=torch.float64,requires_grad=True)
    b=torch.randn(2,4,generator=g,dtype=torch.float64,requires_grad=True)
    u=a.new_tensor([1,0,0,0])
    for function,inputs in ((dot,(a,b)),(lambda v:vector_norm(v,u),(a[None],)),
                            (scalar_norm,(a,)),(lambda p:condition(p,torch.ones(p.shape[:2],dtype=torch.bool),u)[0],(a[None],))):
        if not torch.autograd.gradcheck(function,inputs,eps=1e-6,rtol=1e-3,atol=1e-5):raise ValueError('Primitive gradcheck')
    model=ScalarVectorTransformer(width=4,vector_width=1,heads=1,depth=1,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(1,2);x.requires_grad_();p.requires_grad_()
    if not torch.autograd.gradcheck(lambda xx,pp:model.forward_core(xx,pp,m),(x,p),eps=1e-6,rtol=1e-3,atol=1e-5):
        raise ValueError('Complete tiny block/readout gradcheck')
    direction=torch.randn(x.shape,generator=g,dtype=x.dtype)
    analytic=float((torch.autograd.grad(model.forward_core(x,p,m).sum(),x)[0]*direction).sum())
    rows=[]
    for step in (1e-4,1e-5,1e-6):
        estimate=float(((model.forward_core(x+step*direction,p,m).sum()-model.forward_core(x-step*direction,p,m).sum())/(2*step)).detach())
        if abs(estimate-analytic)>1e-5+1e-3*abs(analytic):raise ValueError('Directional derivative')
        rows.append(dict(step=step,actual=analytic,reference=estimate))
    return dict(primitive_gradchecks=4,complete_core_gradcheck=True,directional=rows)

def set_checks():
    model=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(2,7);order=torch.tensor([6,1,4,2,5,0,3]);before=model.forward_core(x,p,m)
    perm=comparison(model.forward_core(x[:,order],p[:,order],m[:,order]),before,1e-8,1e-10)
    poisoned=x.clone();poisoned[~m]=float('nan');poisonp=p.clone();poisonp[~m]=float('inf')
    pad=comparison(model.forward_core(poisoned,poisonp,m),before,1e-8,1e-10)
    x.requires_grad_();p.requires_grad_();grads=torch.autograd.grad(model.forward_core(x,p,m).sum(),(x,p))
    if any(bool(g[~m].count_nonzero()) for g in grads):raise ValueError('Masked input gradients')
    independent=comparison(model.forward_core(x[:1],p[:1],m[:1]),before[:1],1e-8,1e-10)
    original=model.forward_core(x,p,m,return_states=True);changed=model.forward_core(x[:,order],p[:,order],m[:,order],return_states=True)
    extended=torch.cat((torch.tensor([0]),order+1))
    particle_scalar=comparison(changed[1],original[1][:,extended],1e-8,1e-10)
    particle_vector=comparison(changed[2],original[2][:,extended],1e-8,1e-10)
    # Duplicates remain two valid entries and must affect count/mean exactly.
    xx,pp,mm=fixtures.core(1,2);mm[:]=True
    duplicated_x=torch.cat((xx,xx[:,:1]),1);duplicated_p=torch.cat((pp,pp[:,:1]),1);duplicated_m=torch.ones(1,3,dtype=torch.bool)
    q,mean,loga=condition(duplicated_p,duplicated_m,model.observer)
    duplicate_mean=comparison(mean,q.mean(1),1e-8,1e-10)
    expected_scale=(1+(duplicated_p/20).square().sum(-1).mean(-1)).sqrt().log()
    duplicate_scale=comparison(loga,expected_scale,1e-8,1e-10)
    dupe=model.forward_core(duplicated_x,duplicated_p,duplicated_m)
    if float((dupe-model.forward_core(xx,pp,mm)).detach().abs().max())<=1e-9:raise ValueError('False duplicate-count invariance')
    swap=torch.tensor([2,1,0]);duplicate_permutation=comparison(model.forward_core(duplicated_x[:,swap],duplicated_p[:,swap],duplicated_m),dupe,1e-8,1e-10)
    return dict(permutation=perm,padding=pad,batch_independence=independent,masked_gradient_zero=True,
        particle_scalar=particle_scalar,particle_vector=particle_vector,duplicate_mean=duplicate_mean,
        duplicate_scale=duplicate_scale,duplicate_permutation=duplicate_permutation)

def math_checks(device=None,*,small=False):
    # Math proofs stay independently FP64 on CPU; allocated-GPU equivalence is separate.
    lengths=(1,3) if small else (1,2,17,65,97,128)
    rows=[_reference_case(n,kind) for n in lengths for kind in KINDS]
    return dict(passed=True,execution='cpu_fp64_independent',cases=rows,
        transformations=transformation_checks(),derivatives=numerical_derivatives(),sets=set_checks(),coupling=coupling_checks(),cancellation=cancellation_checks())


def cancellation_checks():
    rows=[]
    for b in ([1e8,1e8,-1.,1.],[1e8,-1e8,1.,-1.],[0.,1.,2.,3.]):
        a=torch.tensor([[1e8,1e8,1.,-1.]],dtype=torch.float32);other=torch.tensor([b],dtype=torch.float32)
        actual=dot(a,other).double();reference=oracle.minkowski(a.double(),other.double())
        scale=(a.double()*other.double()).abs().sum(-1);limit=8*torch.finfo(torch.float32).eps*scale
        if not bool(((actual-reference).abs()<=limit).all()):raise ValueError('Rounded-operand cancellation envelope')
        rows.append(dict(rounded_a=a.tolist(),rounded_b=other.tolist(),actual=float(actual[0]),reference=float(reference[0]),
            absolute_product_sum=float(scale[0]),limit=float(limit[0])))
    return rows

def _active_case(device,*,amp=False,n=3,seed=618):
    """All 277 tensors, with independent complete model values/gradients."""
    from . import runtime as R
    from part_ev_screen.precision import model_precision
    model=build_model(trim=False,checkpointed=False).to(device).eval()
    x,p,m=fixtures.core(2,n,dtype=torch.float32,seed=seed);x=x.to(device);p=p.to(device);m=m.to(device)
    reference_params={k:v.detach().double().clone().requires_grad_() for k,v in model.named_parameters()}
    reference=oracle.forward(x.double(),p.double(),m,reference_params,heads=8,depth=12)
    with model_precision(model,device,training=amp):actual=model.forward_core(x,p,m)
    paired=None
    if amp:
        fp32=model.forward_core(x,p,m)
        paired=dict(value=comparison(actual,fp32,2e-3,2e-3),reference='actual_fp32_execution')
    rtol,atol=(2e-3,2e-3) if amp else (2e-5,2e-6)
    value=comparison(actual,reference,rtol,atol)
    weights=torch.arange(1,11,device=device,dtype=torch.float32)[None]/10
    gs=torch.autograd.grad((actual.float()*weights).sum(),tuple(model.parameters()))
    if amp:
        fg=torch.autograd.grad((fp32.float()*weights).sum(),tuple(model.parameters()))
        paired['gradients']={name:comparison(a,b,1e-2,1e-3) for name,a,b in zip(reference_params,gs,fg)}
    rs=torch.autograd.grad((reference*weights.double()).sum(),tuple(reference_params.values()))
    gradients={}
    for name,a,b in zip(reference_params,gs,rs):
        if not bool(a.isfinite().all()):raise ValueError('Nonfinite route '+name)
        gradients[name]=comparison(a,b,*((1e-2,1e-3) if amp else (2e-4,2e-5)))
    return dict(passed=True,amp=amp,parameters=2472074,gradient_tensors=len(gs),value=value,
                gradients=gradients,amp_to_fp32=paired,n=n,active_parameters=[name for name,g in zip(reference_params,gs) if bool(g.count_nonzero())],
                execution='gh200' if device.type=='cuda' else 'cpu')

def active(device,*,amp=False,packet_root=None,identity=None,emulate_cpu=False):
    if amp:
        from .amp_verification import active as qualify
        return qualify(device,root=packet_root,identity=identity,emulate_cpu=emulate_cpu)
    cases=[_active_case(device,amp=amp,n=n,seed=seed) for n,seed in ((3,618),(7,1770))]
    result=dict(cases[0]);result['cases']=cases
    result['active_parameters']=sorted(set().union(*(set(c['active_parameters']) for c in cases)))
    if set(result['active_parameters'])!=set(result['gradients']):raise ValueError('Inactive intended route over frozen fixture union')
    result['value']=max((c['value'] for c in cases),key=lambda r:r['maximum_tolerance_ratio'])
    result['gradients']={name:max((c['gradients'][name] for c in cases),key=lambda r:r['maximum_tolerance_ratio']) for name in result['gradients']}
    return result

def learning(device):
    from . import runtime as R
    model,opt,scaler=R.fresh('candidate',device,trim=False);values,y=R.tensors(fixtures.learning_batch(),device)
    initial={n:p.detach().clone() for n,p in model.named_parameters()};history=[];active=set();successes=[];initial_scale=scaler.get_scale()
    for index in range(64):
        row=R.step(model,opt,scaler,values,y,index,audit=index==0,amp=device.type=='cuda')
        active.update(n for n,p in model.named_parameters() if p.grad is not None and bool(p.grad.isfinite().all()) and bool(p.grad.count_nonzero()))
        history.append(row)
        if not row['skipped']:successes.append(row['loss'])
        if len(successes)==16:break
    changed={n for n,p in model.named_parameters() if not torch.equal(p.detach(),initial[n])}
    expected=set(initial)
    if len(successes)!=16 or active!=expected or changed!=expected or sum(successes[-4:])>=sum(successes[:4]):
        raise ValueError('Actual Ranger learning/route gate failed: '+str(dict(successes=len(successes),missing=sorted(expected-active),unchanged=sorted(expected-changed),losses=successes)))
    return model,opt,scaler,dict(passed=True,successful_updates=16,attempts=len(history),history=history,initial_scale=initial_scale,initial_lookahead=0,
        active_parameters=sorted(active),changed_parameters=sorted(changed),initial_loss_mean=sum(successes[:4])/4,
        final_loss_mean=sum(successes[-4:])/4,execution='gh200' if device.type=='cuda' else 'cpu')

def execution(device):
    from part_ev_screen.precision import model_precision
    from part_ev_fullscale.checkpoint import capture_rank_state
    from .restart import compare
    from . import runtime as R
    a=build_model(trim=False,checkpointed=True).to(device).train()
    b=build_model(trim=False,checkpointed=False).to(device).train();b.load_state_dict(a.state_dict())
    x,p,m=fixtures.core(2,3,dtype=torch.float32);x=x.to(device);p=p.to(device);m=m.to(device)
    outputs=[];states=[];gradients=[]
    for target in (a,b):
        R.seed_everything(993);target.zero_grad(set_to_none=True)
        with model_precision(target,device,training=device.type=='cuda'):
            y1=target.forward_core(x,p,m);y2=target.forward_core(x*.7,p*.8,m)
        (y1.float().square().mean()+y2.float().square().mean()).backward()
        outputs.append((y1.detach(),y2.detach()));states.append(capture_rank_state(target))
        gradients.append({n:v.grad.detach().clone() for n,v in target.named_parameters()})
    compare(states[0],states[1],exact=True)
    tolerance=(2e-3,2e-3) if device.type=='cuda' else (2e-5,2e-6)
    values=[comparison(x,y,*tolerance) for x,y in zip(outputs[0],outputs[1])]
    gradient_tolerance=(1e-2,1e-3) if device.type=='cuda' else (2e-4,2e-5)
    grads={n:comparison(gradients[0][n],gradients[1][n],*gradient_tolerance) for n in gradients[0]}
    tiny=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=False,checkpointed=False).double().train()
    xx,pp,mm=fixtures.core(1,67);explicit=fixtures.masks(1,68,8,2,2,2)
    chunked=tiny.forward_core(xx,pp,mm,masks=explicit)
    for block in tiny.blocks:block.attention.query_chunk=129
    dense=tiny.forward_core(xx,pp,mm,masks=explicit)
    chunk=comparison(chunked,dense,1e-8,1e-10)
    chunk_gradients={n:comparison(a,b,1e-7,1e-9) for (n,_),a,b in zip(tiny.named_parameters(),
        torch.autograd.grad(chunked.sum(),tuple(tiny.parameters())),torch.autograd.grad(dense.sum(),tuple(tiny.parameters())))}
    # Native trimmer equivalence includes its post-five-call random permutation.
    wrapper=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=True,checkpointed=False).train()
    direct=deepcopy(wrapper.trimmer);captured=[]
    def hook(_mod,_args,result):captured.append((tuple(v.detach().clone() if isinstance(v,torch.Tensor) else v for v in result),capture_rank_state(torch.nn.Identity())))
    handle=wrapper.trimmer.register_forward_hook(hook)
    try:
        for i in range(8):
            xs,_=R.tensors(R.fixed_batch(2,17),torch.device('cpu'));xs[3][0,0,7:]=False
            R.seed_everything(880+i);expected=direct(torch.cat((xs[1],xs[0]),1),xs[2],xs[3],None);rng=capture_rank_state(torch.nn.Identity())
            R.seed_everything(880+i);wrapper(*xs)
            result,seen=captured[-1]
            for actual,reference in zip(result,expected):
                if isinstance(actual,torch.Tensor):compare(actual,reference,exact=True)
            compare(rng,seen,exact=True)
            if wrapper.trimmer._counter!=direct._counter:raise ValueError('Native trimmer counter changed')
    finally:handle.remove()
    def crash(*_):raise RuntimeError('injected block exception')
    handle=a.blocks[5].register_forward_hook(crash)
    try:
        try:a.forward_core(x,p,m)
        except RuntimeError as error:
            if 'injected block exception' not in str(error):raise
        else:raise ValueError('Exception fixture did not execute')
    finally:handle.remove()
    from .observations import PHASE
    a.train();a.zero_grad(set_to_none=True)
    with model_precision(a,device,training=device.type=='cuda'):unfinished=a.forward_core(x,p,m)
    def recompute_crash(*_):
        if PHASE.get()=='recompute':raise RuntimeError('injected recomputation exception')
    handle=a.blocks[5].register_forward_hook(recompute_crash)
    try:
        try:unfinished.float().square().mean().backward()
        except RuntimeError as error:
            if 'injected recomputation exception' not in str(error):raise
        else:raise ValueError('Recomputation exception fixture did not execute')
    finally:handle.remove();a.zero_grad(set_to_none=True)
    if PHASE.get()!='forward':raise ValueError('Recomputation context leaked after exception')
    del unfinished
    a.eval();b.eval()
    with torch.no_grad():cleanup=comparison(a.forward_core(x,p,m),b.forward_core(x,p,m),2e-5,2e-6)
    return dict(passed=True,checkpoint_rng_exact=True,two_graphs=True,native_trimmer_exact=True,
                values=values,gradients=grads,chunking=chunk,chunk_gradients=chunk_gradients,trimmer_calls=8,cleanup=cleanup,
                recompute_exception_cleanup=True,execution='gh200' if device.type=='cuda' else 'cpu')

def coupling_checks():
    """Fixed-weight route interventions are correctness probes, not trained controls."""
    model=ScalarVectorTransformer(width=8,vector_width=2,heads=2,depth=2,trim=False,checkpointed=False).double().eval()
    block=model.blocks[0];cut=deepcopy(block)
    with torch.no_grad():cut.d_s.weight.zero_();cut.d_s.bias.zero_();cut.p_t.weight.zero_()
    generator=torch.Generator().manual_seed(126)
    s=torch.randn(1,3,8,generator=generator,dtype=torch.float64,requires_grad=True)
    v=torch.randn(1,3,2,4,generator=generator,dtype=torch.float64,requires_grad=True)
    valid=torch.ones(1,3,dtype=torch.bool);observer=s.new_tensor([1,0,0,0])
    so,vo=block(s,v,valid,observer);cs,cv=cut(s,v,valid,observer)
    sv=torch.autograd.grad(vo.square().sum(),s,retain_graph=True)[0]
    sv_cut=torch.autograd.grad(cv.square().sum(),s,retain_graph=True)[0]
    vs=torch.autograd.grad(so.square().sum(),v)[0]
    vs_cut=torch.autograd.grad(cs.square().sum(),v)[0]
    x,p,m=fixtures.core(2,3)
    logits=model.forward_core(x,p,m)
    tail=torch.autograd.grad(logits.square().sum(),model.blocks[-1].out_v.weight)[0]
    without=deepcopy(model)
    with torch.no_grad():without.classifier1.weight[:,without.width:]=0
    removed=torch.autograd.grad(without.forward_core(x,p,m).square().sum(),without.blocks[-1].out_v.weight)[0]
    row=dict(scalar_to_vector_jacobian_norm=float(sv.detach().norm()),vector_to_scalar_jacobian_norm=float(vs.detach().norm()),
        direct_scalar_to_vector_difference=float((sv-sv_cut).detach().norm()),direct_vector_to_scalar_difference=float((vs-vs_cut).detach().norm()),
        final_vector_tail_gradient=float(tail.detach().norm()),tail_without_vector_readout=float(removed.detach().norm()))
    if any(row[k]<=1e-9 for k in row if k!='tail_without_vector_readout') or row['tail_without_vector_readout']!=0:
        raise ValueError('Missing explicit coupled/readout route: '+str(row))
    return row

def failures(device):
    from . import runtime as R
    rejected=[]
    for kind in ('empty','nan','inf','shape','observer','metric'):
        model=build_model(trim=False,checkpointed=False).to(device)
        values,_=R.tensors(R.fixed_batch(2,3),device)
        if kind=='empty':values[-1].zero_()
        if kind in ('nan','inf'):values[1][0,0,0]=float(kind)
        if kind=='shape':values[0]=values[0][:,:1]
        if kind=='observer':model.observer[0]=2
        if kind=='metric':model.metric[0]=-1
        try:model(*values)
        except (ValueError,FloatingPointError):rejected.append(kind)
        else:raise ValueError('Failed to reject bad model input: '+kind)
    return dict(passed=True,rejected_cases=len(rejected),cases=rejected)

def overflow(device):
    from . import runtime as R
    from .restart import cpu_copy,compare
    model,opt,_=R.fresh('candidate',device,trim=False)
    scaler=torch.amp.GradScaler(device.type,enabled=True)
    values,y=R.tensors(fixtures.learning_batch(10,3),device)
    R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda')
    initial=cpu_copy(opt.state_dict());parameters=cpu_copy(model.state_dict());scale=scaler.get_scale()
    row=R.step(model,opt,scaler,values,y,1,amp=device.type=='cuda',inject_overflow=True)
    compare(cpu_copy(opt.state_dict()),initial,exact=True);compare(cpu_copy(model.state_dict()),parameters,exact=True)
    if row['skipped']!=1 or row['attempt']!=2 or scaler.get_scale()!=scale/2:raise ValueError('Incorrect actual overflow accounting')
    return dict(passed=True,skipped=1,optimizer_exact=True,attempt_advanced=True,attempt=row['attempt'],
        initial_scale=scale,final_scale=scaler.get_scale(),lookahead=opt.step_counter,
        execution='gh200' if device.type=='cuda' else 'cpu_real_scaler')
