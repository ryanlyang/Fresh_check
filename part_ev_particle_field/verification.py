"""Executed independent mathematical, route, precision and Ranger proofs."""
from copy import deepcopy
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from . import oracle,fixtures
from .model import ParticleFieldTransformer,build_model,inventory
from .geometry import geometry
from .basis import basis
from .measures import measures
from .field import Field,local_contrast

KINDS=('ordinary','zero_energy','concentrated','seam','tails','cancellation','extreme','duplicates','boundary')

def comparison(actual,reference,rtol,atol):
    a=actual.detach().double().flatten();b=reference.detach().double().flatten()
    if a.shape!=b.shape or not a.numel() or not bool(torch.isfinite(a).all()&torch.isfinite(b).all()):raise ValueError('Malformed independent comparison')
    ratio=(a-b).abs()/(atol+rtol*b.abs());i=int(ratio.argmax())
    row=dict(actual=float(a[i]),reference=float(b[i]),maximum_error=float((a-b).abs().max()),
        maximum_tolerance_ratio=float(ratio[i]),rtol=rtol,atol=atol,elements=a.numel())
    if row['maximum_tolerance_ratio']>1:raise ValueError('Independent reference bound: '+str(row))
    return row

def _reference_case(n,kind):
    g=torch.Generator().manual_seed(638+n*31+KINDS.index(kind));x,p,valid=fixtures.core(1,n)
    points=x[...,17:19].clone();energy=p[...,3].clone()
    if kind=='zero_energy':energy.zero_()
    if kind=='concentrated':energy.zero_();energy[:,0]=1e8
    if kind=='seam':points[...,1]=math.pi+torch.linspace(-1e-7,1e-7,n)
    if kind=='tails':points[...,0]=torch.linspace(-100.,100.,n)
    if kind=='extreme':energy*=1e30
    if kind=='duplicates':points[:]=points[:,:1]
    if kind=='boundary':points[...,0]=torch.arange(n,dtype=torch.float64)*.2;points[...,1]=0
    points.requires_grad_();energy.requires_grad_();score=torch.randn(1,n,generator=g,dtype=torch.float64,requires_grad=True)
    z=torch.tanh(torch.randn(1,n,4,generator=g,dtype=torch.float64));z[...,0]=1
    if kind=='cancellation':z[...,1]=torch.where(torch.arange(n)%2==0,1.,-1.).double()
    z=torch.where(valid[...,None],z,0).requires_grad_()
    field=Field(4,2,8,16).double()
    for param in field.parameters():torch.nn.init.normal_(param,0,.2,generator=g)
    psi,kernel,raw,total,fractions,floor,count=geometry(points,energy,valid)
    mu,stats=measures(score,valid,raw,total,fractions,floor,count)
    actual,c,filtered,*_=field(z,mu,psi,intermediates=True);local=local_contrast(z,kernel,valid)
    ref_mu,ref_stats=oracle.weights(score,energy,valid)
    clean=torch.where(valid[...,None],points,0)
    reference,ref_c,ref_filtered=oracle.exchange(clean,z,ref_mu,field.U,field.D,field.theta_R,field.theta_I)
    reference=torch.where(valid[...,None,None],reference,0);ref_local=oracle.local(clean,z,valid)
    cotangent=torch.randn(actual.shape,generator=g,dtype=actual.dtype)
    def objective(out,cc,ll,ss,mm):return (out*cotangent).sum()+.01*cc.sum()+.03*ll.sum()+.02*ss.sum()+.01*mm.square().sum()
    inputs=(points,z,energy,score,*field.parameters())
    a=torch.autograd.grad(objective(actual,c,local,stats,mu),inputs,retain_graph=True)
    b=torch.autograd.grad(objective(reference,ref_c,ref_local,ref_stats,ref_mu),inputs)
    return dict(n=n,kind=kind,value=comparison(actual,reference,1e-8,1e-10),
        intermediates={k:comparison(u,v,1e-8,1e-10) for k,u,v in [('coefficients',c,ref_c),('filtered',filtered,ref_filtered),
            ('local',local,ref_local),('measures',mu,ref_mu),('statistics',stats,ref_stats)]},
        gradients={name:comparison(u,v,1e-7,1e-9) for name,u,v in zip(('points','values','energy','score','U','D','theta_R','theta_I'),a,b)})

def kernel_checks():
    rows=[]
    for kind in ('identity','real','imaginary','mixed'):
        g=torch.Generator().manual_seed(592);x,p,m=fixtures.core(1,3);points=x[...,17:19].requires_grad_()
        z=torch.randn(1,3,4,generator=g,dtype=torch.float64,requires_grad=True)
        raw=torch.rand(1,2,3,generator=g,dtype=torch.float64,requires_grad=True);mu=raw/raw.sum(-1,keepdim=True)
        field=Field(4,2,8,16).double()
        for param in field.parameters():torch.nn.init.normal_(param,0,.2,generator=g)
        with torch.no_grad():
            if kind=='identity':field.U.zero_()
            if kind=='real':field.theta_I.zero_()
            if kind=='imaginary':field.theta_R.zero_()
        out=field(z,mu,basis(points[...,0],points[...,1]))
        dense=oracle.spatial(points,z,mu,field.U,field.D,field.theta_R,field.theta_I)
        operands=(points,z,raw,*field.parameters());weight=torch.randn(out.shape,generator=g,dtype=out.dtype)
        ga=torch.autograd.grad((out*weight).sum(),operands,retain_graph=True);gb=torch.autograd.grad((dense*weight).sum(),operands)
        rows.append(dict(kind=kind,value=comparison(out,dense,1e-8,1e-10),gradients={k:comparison(a,b,1e-7,1e-9)
            for k,a,b in zip(('points','values','mass','U','D','theta_R','theta_I'),ga,gb)}))
    return rows

def whole_reference():
    model=ParticleFieldTransformer(width=8,depth=2,channels=4,rank=2,eta_modes=3,phi_frequencies=2,trim=False,checkpointed=False).double().train()
    x,p,m=fixtures.core(2,3);x.requires_grad_();p.requires_grad_();masks=fixtures.masks(2,3,8,2)
    params={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    result=model.forward_core(x,p,m,masks=masks,return_states=True)
    reference=oracle.model(x,p,m,params,depth=2,masks=masks,return_states=True)
    weights=torch.arange(1,11,dtype=x.dtype)[None]/10
    a=torch.autograd.grad((result[0]*weights).sum(),(*model.parameters(),x,p));b=torch.autograd.grad((reference[0]*weights).sum(),(*params.values(),x,p))
    return dict(value=comparison(result[0],reference[0],1e-8,1e-10),
        intermediates={k:comparison(u,v,1e-8,1e-10) for k,u,v in zip(('states','measures','statistics'),result[1:],reference[1:4])},
        gradients={k:comparison(u,v,1e-7,1e-9) for k,u,v in zip((*params,'ordinary','momentum'),a,b)},explicit_dropout=True)

def numerical_derivatives():
    small=ParticleFieldTransformer(width=4,depth=1,channels=3,rank=1,eta_modes=2,phi_frequencies=1,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(1,2);x.requires_grad_();p.requires_grad_()
    if not torch.autograd.gradcheck(lambda a,b:small.forward_core(a,b,m),(x,p),eps=1e-6,rtol=1e-3,atol=1e-5):raise ValueError('Complete core gradcheck')
    tiny=Field(2,1,2,1).double()
    generator=torch.Generator().manual_seed(193)
    for q in tiny.parameters():torch.nn.init.normal_(q,0,.2,generator=generator)
    coordinates=x[...,17:19].detach().clone().requires_grad_();values=torch.randn(1,2,2,generator=generator,dtype=x.dtype,requires_grad=True)
    masses=torch.rand(1,2,2,generator=generator,dtype=x.dtype,requires_grad=True)
    parameter_names=[n for n,_ in tiny.named_parameters()];parameter_values=tuple(tiny.parameters())
    def field_fn(pos,z,raw,*parameters):
        return torch.func.functional_call(tiny,dict(zip(parameter_names,parameters)),(z,raw/raw.sum(-1,keepdim=True),basis(pos[...,0],pos[...,1],eta_modes=2,phi_frequencies=1)))
    if not torch.autograd.gradcheck(field_fn,(coordinates,values,masses,*parameter_values),eps=1e-6,rtol=1e-3,atol=1e-5):raise ValueError('Field/factor/phase gradcheck')
    direction=torch.randn(x.shape,generator=generator,dtype=x.dtype);objective=small.forward_core(x,p,m).sum()
    analytic=float((torch.autograd.grad(objective,x)[0]*direction).sum());rows=[]
    for step in (1e-4,1e-5,1e-6):
        estimate=float(((small.forward_core(x+step*direction,p,m).sum()-small.forward_core(x-step*direction,p,m).sum())/(2*step)).detach())
        if abs(estimate-analytic)>1e-5+1e-3*abs(analytic):raise ValueError('Directional derivative bound')
        rows.append(dict(step=step,analytic=analytic,estimate=estimate,error=abs(estimate-analytic)))
    return dict(complete_core_gradcheck=True,field_factor_phase_gradcheck=True,directional=rows)

def set_checks():
    model=ParticleFieldTransformer(width=8,depth=2,channels=4,rank=2,eta_modes=3,phi_frequencies=2,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(2,7);order=torch.tensor([6,1,4,2,5,0,3]);original=model.forward_core(x,p,m,return_states=True)
    changed=model.forward_core(x[:,order],p[:,order],m[:,order],return_states=True)
    poisoned=x.clone();pp=p.clone();poisoned[~m]=float('nan');pp[~m]=float('inf')
    padded=model.forward_core(poisoned,pp,m)
    x.requires_grad_();p.requires_grad_();grads=torch.autograd.grad(model.forward_core(x,p,m).sum(),(x,p))
    if any(bool(g[~m].count_nonzero()) for g in grads):raise ValueError('Masked input gradient')
    duplicate_x=torch.cat((x,x[:,:1]),1);duplicate_p=torch.cat((p,p[:,:1]),1);duplicate_m=torch.cat((m,m[:,:1]),1)
    duplicated=model.forward_core(duplicate_x,duplicate_p,duplicate_m,return_states=True)
    count_difference=float((duplicated[3][:,0]-original[3][:,0]).detach().min())
    if count_difference!=1/128:raise ValueError('Duplicate constituent count erased')
    return dict(permutation=comparison(changed[0],original[0],1e-8,1e-10),
        equivariance=comparison(changed[1],original[1][:,order],1e-8,1e-10),
        padding=comparison(padded,original[0],1e-8,1e-10),masked_gradient_zero=True,
        batch_independence=comparison(model.forward_core(x[:1],p[:1],m[:1]),original[0][:1],1e-8,1e-10),
        duplicate_count_increment=count_difference)

def phase_checks():
    g=torch.Generator().manual_seed(377);points=torch.randn(1,3,2,generator=g,dtype=torch.float64)
    z=torch.randn(1,3,4,generator=g,dtype=torch.float64);mu=torch.rand(1,2,3,generator=g,dtype=torch.float64);mu/=mu.sum(-1,keepdim=True)
    field=Field(4,2,8,16).double()
    for q in field.parameters():torch.nn.init.normal_(q,0,.2,generator=g)
    original=field(z,mu,basis(points[...,0],points[...,1]));rows=[]
    for shift in (-2*math.pi,-.73,.51,2*math.pi):
        moved=points.clone();moved[...,1]+=shift
        rows.append(dict(shift=shift,value=comparison(field(z,mu,basis(moved[...,0],moved[...,1])),original,1e-8,1e-10)))
    swapped=deepcopy(field)
    with torch.no_grad():swapped.theta_I.neg_()
    difference=float((original-swapped(z,mu,basis(points[...,0],points[...,1]))).detach().abs().max())
    if difference<=1e-8:raise ValueError('Odd response inactive')
    return dict(conditional_shifts=rows,imaginary_sign_flip_difference=difference,claim='source features and measures held fixed; not whole-classifier shift invariance')

def coupling_checks():
    model=ParticleFieldTransformer(width=8,depth=2,channels=4,rank=2,eta_modes=3,phi_frequencies=2,trim=False,checkpointed=False).double().eval()
    x,p,m=fixtures.core(1,3);m[:]=True;x.requires_grad_();captured=[];returned=[]
    handles=[b.field.register_forward_pre_hook(lambda mod,args:captured.append(args)) for b in model.blocks]
    handles += [b.field.register_forward_hook(lambda mod,args,out:returned.append(out)) for b in model.blocks]
    try:logits=model.forward_core(x,p,m)
    finally:
        for h in handles:h.remove()
    first=returned[0];cross=torch.autograd.grad(first[:,2].square().sum(),x,retain_graph=True)[0]
    z,mu,psi=captured[1];later=oracle.coefficients(psi,z,mu)
    refreshed=torch.autograd.grad(later.square().sum(),first,retain_graph=True)[0]
    phase=fixtures.core(1,3)[0][...,17:19].clone().requires_grad_();z0,mu0,_=captured[0]
    explicit=model.blocks[0].field(z0.detach(),mu0.detach(),basis(phase[...,0],phase[...,1],eta_modes=3,phi_frequencies=2))
    pg=torch.autograd.grad(explicit.square().sum(),phase)[0]
    row=dict(source_pid_to_other_field=abs(float(cross[0,0,6])),source_displacement_to_other_field=abs(float(cross[0,0,11])),
        positional_return_derivative=float(pg.norm()),early_field_to_later_coefficients=float(refreshed.norm()))
    if not all(v>1e-10 for v in row.values()):raise ValueError('Required contextual field route missing: '+str(row))
    return row

def cancellation_checks():
    rows=[];eps=torch.finfo(torch.float32).eps
    for kind,length in (('analysis',128),('rank_projection',32),('eta_mixing',8),('field_return',264)):
        a=torch.linspace(-1,1,length,dtype=torch.float32);b=torch.where(torch.arange(length)%2==0,1.,-1.)
        a[::2]=a[1::2];b[-1]+=1e-7
        actual=float((a[None]@b[:,None])[0,0]);reference=float((a.double()*b.double()).sum())
        scale=float((a.double()*b.double()).abs().sum());limit=4*(length*eps/(1-length*eps))*scale
        error=abs(actual-reference);ratio=error/limit if limit else 0.
        if error>limit:raise ValueError('Rounded-operand contraction envelope')
        rows.append(dict(kind=kind,length=length,rounded_a=a.tolist(),rounded_b=b.tolist(),actual=actual,reference=reference,
            absolute_product_sum=scale,limit=limit,ratio=ratio))
    return rows

def math_checks(device=None,*,small=False):
    lengths=(1,3) if small else (1,2,17,65,97,128)
    return dict(passed=True,execution='cpu_fp64_independent',cases=[_reference_case(n,k) for n in lengths for k in KINDS],
        kernel=kernel_checks(),whole=whole_reference(),derivatives=numerical_derivatives(),sets=set_checks(),
        phases=phase_checks(),coupling=coupling_checks(),cancellation=cancellation_checks())

def _active_case(device,*,amp=False,n=3,seed=618):
    from part_ev_screen.precision import model_precision
    model=build_model(trim=False,checkpointed=False).to(device).eval()
    x,p,m=fixtures.core(2,n,dtype=torch.float32,seed=seed);x=x.to(device);p=p.to(device);m=m.to(device)
    reference_params={k:v.detach().double().clone().requires_grad_() for k,v in model.named_parameters()}
    reference=oracle.model(x.double(),p.double(),m,reference_params)
    with model_precision(model,device,training=amp):actual=model.forward_core(x,p,m)
    fp32=model.forward_core(x,p,m) if amp else None
    weights=torch.arange(1,11,device=device,dtype=torch.float32)[None]/10
    grads=torch.autograd.grad((actual.float()*weights).sum(),tuple(model.parameters()),retain_graph=True)
    reference_grads=torch.autograd.grad((reference*weights.double()).sum(),tuple(reference_params.values()),retain_graph=True)
    paired=None
    if amp:
        fp32_grads=torch.autograd.grad((fp32*weights).sum(),tuple(model.parameters()),retain_graph=True)
        paired=dict(reference='actual_fp32_execution',value=comparison(actual,fp32,2e-3,2e-3),
            gradients={n:comparison(a,b,1e-2,1e-3) for n,a,b in zip(reference_params,grads,fp32_grads)})
    # In addition to the fixed well-scaled cotangent, authenticate the actual
    # training objective. Both use the same declared elementwise tolerances.
    labels=torch.tensor([0,9],device=device)
    loss=F.cross_entropy(actual.float(),labels);reference_loss=F.cross_entropy(reference,labels)
    ce_grads=torch.autograd.grad(loss,tuple(model.parameters()))
    ce_reference=torch.autograd.grad(reference_loss,tuple(reference_params.values()))
    ce=dict(targets=[0,9],loss=comparison(loss,reference_loss,*((2e-3,2e-3) if amp else (2e-5,2e-6))),
        gradients={name:comparison(a,b,*((1e-2,1e-3) if amp else (2e-4,2e-5))) for name,a,b in zip(reference_params,ce_grads,ce_reference)})
    if amp:
        fp32_loss=F.cross_entropy(fp32,labels);fp32_ce=torch.autograd.grad(fp32_loss,tuple(model.parameters()))
        ce['amp_to_fp32']=dict(reference='actual_fp32_execution',loss=comparison(loss,fp32_loss,2e-3,2e-3),
            gradients={name:comparison(a,b,1e-2,1e-3) for name,a,b in zip(reference_params,ce_grads,fp32_ce)})
    return dict(passed=True,amp=amp,n=n,parameters=2458763,gradient_tensors=len(grads),cross_entropy=ce,
        active_parameters=[name for name,g in zip(reference_params,grads) if bool(g.isfinite().all()) and bool(g.count_nonzero())],
        value=comparison(actual,reference,*((2e-3,2e-3) if amp else (2e-5,2e-6))),
        gradients={name:comparison(a,b,*((1e-2,1e-3) if amp else (2e-4,2e-5))) for name,a,b in zip(reference_params,grads,reference_grads)},
        amp_to_fp32=paired,execution='gh200' if device.type=='cuda' else 'cpu')

def active(device,*,amp=False,packet_root=None,identity=None):
    if amp:
        from .amp_verification import active as raw_active
        return raw_active(device,root=packet_root,identity=identity)
    cases=[_active_case(device,amp=amp,n=n,seed=seed) for n,seed in ((3,618),(7,1770))]
    row=dict(cases[0],cases=cases)
    row['active_parameters']=sorted(set().union(*(set(c['active_parameters']) for c in cases)))
    if set(row['active_parameters'])!=set(row['gradients']):raise ValueError('Inactive field parameter over frozen fixture union')
    row['value']=max((c['value'] for c in cases),key=lambda r:r['maximum_tolerance_ratio'])
    row['gradients']={n:max((c['gradients'][n] for c in cases),key=lambda r:r['maximum_tolerance_ratio']) for n in row['gradients']}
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
    if len(successes)!=16 or active!=set(initial) or changed!=set(initial) or sum(successes[-4:])>=sum(successes[:4]):raise ValueError('Actual full-field Ranger learning/route gate failed')
    result=dict(passed=True,successful_updates=16,attempts=len(history),history=history,initial_scale=initial_scale,initial_parameter_sha256=initial_hash,
        initial_lookahead=0,active_parameters=sorted(active),changed_parameters=sorted(changed),initial_loss_mean=sum(successes[:4])/4,
        final_loss_mean=sum(successes[-4:])/4,execution='gh200' if device.type=='cuda' else 'cpu')
    if _repeat:
        from . import restart as S
        from .engine import initial_state
        authority=dict(probe='particle_field_fresh_repeat_v1')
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

def failures(device):
    from . import runtime as R
    rejected=[]
    for kind in ('empty','nan','inf','shape','negative_energy','basis_buffer'):
        model=build_model(trim=False,checkpointed=False).to(device);xs,_=R.tensors(R.fixed_batch(2,3),device)
        if kind=='empty':xs[-1].zero_()
        if kind in ('nan','inf'):xs[1][0,0,0]=float(kind)
        if kind=='shape':xs[0]=xs[0][:,:1]
        if kind=='negative_energy':xs[2][0,3,0]=-1
        if kind=='basis_buffer':model.basis_spec[0]=1
        try:model(*xs)
        except (ValueError,FloatingPointError):rejected.append(kind)
        else:raise ValueError('Invalid field model/input was accepted: '+kind)
    return dict(passed=True,rejected_cases=len(rejected),cases=rejected)

def overflow(device):
    from . import runtime as R
    from .restart import cpu_copy,compare
    model,opt,_=R.fresh('candidate',device,trim=False);scaler=torch.amp.GradScaler(device.type,enabled=True)
    xs,y=R.tensors(fixtures.learning_batch(10,3),device)
    for index in range(64):
        first=R.step(model,opt,scaler,xs,y,index,amp=device.type=='cuda')
        if not first['skipped']:break
    else:raise ValueError('Initial scaler never settled')
    weights=cpu_copy(model.state_dict());optimizer=cpu_copy(opt.state_dict());scale=scaler.get_scale();counter=opt.step_counter
    row=R.step(model,opt,scaler,xs,y,index+1,amp=device.type=='cuda',inject_overflow=True)
    compare(cpu_copy(model.state_dict()),weights,exact=True);compare(cpu_copy(opt.state_dict()),optimizer,exact=True)
    if row['skipped']!=1 or row['attempt']!=index+2 or row['scale']!=scale/2 or row['lookahead']!=counter:raise ValueError('Actual overflow did not preserve Ranger state')
    return dict(passed=True,skipped=1,optimizer_exact=True,attempt_advanced=True,attempt=row['attempt'],
        successful_before=1,initial_skipped=index,initial_scale=scale,final_scale=row['scale'],lookahead=counter,
        execution='gh200' if device.type=='cuda' else 'cpu_real_scaler')


def execution(device):
    from part_ev_screen.precision import model_precision
    from part_ev_fullscale.checkpoint import capture_rank_state
    from .restart import compare
    from . import runtime as R
    a=build_model(trim=False,checkpointed=True).to(device).train()
    b=build_model(trim=False,checkpointed=False).to(device).train();b.load_state_dict(a.state_dict())
    x,p,m=fixtures.core(2,3,dtype=torch.float32);x=x.to(device).requires_grad_();p=p.to(device).requires_grad_();m=m.to(device)
    outputs=[];states=[];gradients=[];input_gradients=[]
    for target in (a,b):
        R.seed_everything(993);target.zero_grad(set_to_none=True);x.grad=None;p.grad=None
        with model_precision(target,device,training=device.type=='cuda'):
            y1=target.forward_core(x,p,m);y2=target.forward_core(x*.7,p*.8,m)
        (y1.float().square().mean()+y2.float().square().mean()).backward()
        outputs.append((y1.detach(),y2.detach()));states.append(capture_rank_state(target))
        gradients.append({n:v.grad.detach().clone() for n,v in target.named_parameters()})
        input_gradients.append((x.grad.detach().clone(),p.grad.detach().clone()))
    compare(states[0],states[1],exact=True)
    tolerance=(2e-3,2e-3) if device.type=='cuda' else (2e-5,2e-6)
    values=[comparison(x,y,*tolerance) for x,y in zip(outputs[0],outputs[1])]
    gradient_tolerance=(1e-2,1e-3) if device.type=='cuda' else (2e-4,2e-5)
    grads={n:comparison(gradients[0][n],gradients[1][n],*gradient_tolerance) for n in gradients[0]}
    input_proofs={n:comparison(u,v,*gradient_tolerance) for n,u,v in zip(('ordinary','momentum'),input_gradients[0],input_gradients[1])}
    independent=whole_reference()
    # Native trimmer equivalence includes its post-five-call random permutation.
    wrapper=ParticleFieldTransformer(width=8,channels=4,rank=2,eta_modes=3,phi_frequencies=2,depth=2,trim=True,checkpointed=False).train()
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
    from .observations import collect
    a.train();a.zero_grad(set_to_none=True)
    with collect() as observed:
        with model_precision(a,device,training=device.type=='cuda'):out=a.forward_core(x,p,m)
        before=deepcopy(observed);out.float().square().mean().backward()
        if observed!=before:raise ValueError('Checkpoint recomputation double-counted diagnostics')
    return dict(passed=True,checkpoint_rng_exact=True,two_graphs=True,native_trimmer_exact=True,
                values=values,gradients=grads,input_gradients=input_proofs,independent_dense=independent,trimmer_calls=8,cleanup=cleanup,
                recompute_exception_cleanup=True,diagnostics_not_double_counted=True,execution='gh200' if device.type=='cuda' else 'cpu')
