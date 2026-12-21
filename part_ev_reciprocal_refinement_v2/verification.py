"""Real v2 computations, unchanged references/limits, retained raw witnesses."""
from contextlib import contextmanager
from copy import deepcopy
import torch
from part_ev_reciprocal_refinement import verification as base,oracle as O,packets as Q,observations as Obs
from .model import build_model,nonzero_clone,inventory
from .config import PARITY,AMP_GRADIENT_POLICY,recipe
from .policy import FP16_PROBE_LOSS_SCALE

values=base.values
geometry=base.geometry
fixed_geometry=base.fixed_geometry
weights=base.weights
gradients=base.gradients

def cpu(row):
    if isinstance(row,torch.Tensor):return row.detach().cpu().clone()
    if isinstance(row,dict):return {k:cpu(v) for k,v in row.items()}
    if isinstance(row,(tuple,list)):return type(row)(cpu(v) for v in row)
    return row

def compare(a,b,*,rtol,atol,norm=False):
    if a is None or b is None or a.shape!=b.shape or not a.numel():return dict(passed=False,reason='missing_or_shape')
    a,b=a.detach().double(),b.detach().double()
    if not bool(a.isfinite().all()&b.isfinite().all()):return dict(passed=False,reason='nonfinite')
    delta=a-b;limit=atol+rtol*float(b.norm())
    ratio=float(delta.norm())/limit if norm else float((delta.abs()/(atol+rtol*b.abs())).max())
    return dict(passed=ratio<=1,maximum_tolerance_ratio=ratio,l2_error=float(delta.norm()),
        reference_l2=float(b.norm()),allowed_l2=limit if norm else None,max_abs_error=float(delta.abs().max()),
        elements=a.numel(),rtol=rtol,atol=atol,unit='L2' if norm else 'element')

@contextmanager
def precision(model,device,role):
    old=model.mod.use_amp;model.mod.use_amp=role=='fp16' and device.type=='cuda'
    try:
        with torch.autocast(device.type,dtype=torch.float16,enabled=role=='fp16'):yield
    finally:model.mod.use_amp=old

def fp16_backward(model,loss,features):
    # Fixed qualification scaling, not training, adaptation or an optimizer.
    scale=FP16_PROBE_LOSS_SCALE;(loss*scale).backward()
    scaled=gradients(model);scaled_input=features.grad.detach().cpu().clone()
    return {k:v/scale for k,v in scaled.items()},scaled_input/scale,dict(scale=scale,scaled=scaled,scaled_input_gradient=scaled_input)

def validate_unscale(row):
    proof=row['fp16_probe'];g=row['gradients'];x=row['input_gradient']
    if set(proof)!={'scale','scaled','scaled_input_gradient'} or type(proof['scale']) is not int or proof['scale']!=FP16_PROBE_LOSS_SCALE:raise ValueError('Exact fixed256 proof required')
    if set(proof['scaled'])!=set(g) or len(g)!=147:raise ValueError('All147 scaled gradients required')
    for name,value in proof['scaled'].items():
        if value.dtype!=torch.float32 or g[name].dtype!=torch.float32 or not bool(value.isfinite().all()) or not torch.equal(value/256,g[name]):raise ValueError('Scaled master-gradient mismatch: '+name)
    value=proof['scaled_input_gradient']
    if value.dtype!=torch.float32 or x.dtype!=torch.float32 or not bool(value.isfinite().all()) or not torch.equal(value/256,x):raise ValueError('Scaled input-gradient mismatch')

def run_role(raw,geo,device,role,*,clone_seed=None,backward=False):
    model=build_model(trim=False,checkpointed=False).eval()
    if clone_seed is not None:nonzero_clone(model,clone_seed)
    initial=weights(model);model=model.to(device)
    if role=='fp64':model=model.double()
    xs=values(raw,device,torch.float64 if role=='fp64' else torch.float32)
    if backward:xs[1].requires_grad_()
    with Obs.collect() as samples,fixed_geometry(model,geo),precision(model,device,role):
        with torch.set_grad_enabled(backward):
            logits=model(*xs)
            loss=(logits*torch.arange(1,11,device=device,dtype=torch.float64 if role=='fp64' else torch.float32)/10).sum()
    row=dict(logits=logits.detach().cpu(),samples=cpu(samples['blocks']))
    if backward:
        if role=='fp16':row['gradients'],row['input_gradient'],row['fp16_probe']=fp16_backward(model,loss,xs[1])
        else:loss.backward();row.update(gradients=gradients(model),input_gradient=xs[1].grad.detach().cpu())
    # Frozen BN and no optimizer: masters/buffers must be exactly unchanged,
    # allowing the declared FP64 execution copy of the FP32 initializer.
    after=weights(model)
    if any(not torch.equal(value,after[k].to(value.dtype)) for k,value in initial.items()):raise ValueError('Qualification changed parameters or frozen BN')
    return row

def gradient_report(actual,reference,*,amp):
    if actual.keys()!=reference.keys() or len(actual)!=147:raise ValueError('Complete147 parameter gradients required')
    rows={}
    for name,value in actual.items():
        refs=Q.gradient_units(name,reference[name])
        for unit,x in Q.gradient_units(name,value).items():
            rows[unit]=compare(x,refs[unit],rtol=PARITY['amp_gradient_rtol' if amp else 'active_gradient_rtol'],
                atol=PARITY['amp_gradient_atol' if amp else 'active_gradient_atol'],norm=amp)
    return rows

def gradient_case(n,seed,device):
    raw=base.fixtures.batch(2,n,seed=seed);geo=geometry(values(raw,device)[2])
    roles={role:run_role(raw,geo,device,role,clone_seed=seed,backward=True) for role in ('fp16','fp32','fp64')}
    return dict(n=n,seed=seed,inputs=cpu(raw),geometry=geo.cpu(),roles=roles),gradient_checks(roles)

def gradient_checks(roles):
    checks={}
    try:validate_unscale(roles['fp16']);checks['fp16_unscale']=dict(passed=True)
    except ValueError as error:checks['fp16_unscale']=dict(passed=False,error=str(error))
    for a,b in (('fp32','fp64'),('fp16','fp32'),('fp16','fp64')):
        amp=a=='fp16';x,y=roles[a],roles[b]
        checks[a+'_vs_'+b]=dict(gradients=gradient_report(x['gradients'],y['gradients'],amp=amp),
            input_gradient=compare(x['input_gradient'],y['input_gradient'],rtol=.01 if amp else 2e-5,atol=.001 if amp else 2e-4,norm=amp),
            logits=[compare(v,w,rtol=.002 if amp else 2e-5,atol=.002 if amp else 2e-6,norm=amp) for v,w in zip(x['logits'],y['logits'])])
    return checks

def forward_case(n,seed,device):
    raw=base.fixtures.batch(2,n,seed=seed);geo=geometry(values(raw,device)[2])
    roles={role:run_role(raw,geo,device,role) for role in ('fp16','fp32','fp64')}
    row=dict(n=n,seed=seed,inputs=cpu(raw),geometry=geo.cpu(),roles=roles)
    return row,forward_checks(row)

def forward_checks(row):
    raw=row['inputs'];roles=row['roles'];checks=[]
    def add(kind,a,b,rtol,atol,norm=False,**context):checks.append(dict(kind=kind,context=context,comparison=compare(a,b,rtol=rtol,atol=atol,norm=norm)))
    for block in range(3):
        for step in range(2):
            f={k:v['samples'][str(block)]['steps'][step]['force'] for k,v in roles.items()}
            add('force',f['fp32'],f['fp64'],2e-4,2e-5,block=block,step=step,pair='fp32_vs_fp64')
            for ref in ('fp32','fp64'):
                for jet,(a,b) in enumerate(zip(f['fp16'],f[ref])):add('force',a,b,.002,.002,True,block=block,step=step,jet=jet,pair='fp16_vs_'+ref)
    add('logits',roles['fp32']['logits'],roles['fp64']['logits'],2e-5,2e-6,pair='fp32_vs_fp64')
    for ref in ('fp32','fp64'):
        for jet,(a,b) in enumerate(zip(roles['fp16']['logits'],roles[ref]['logits'])):add('logits',a,b,.002,.002,True,jet=jet,pair='fp16_vs_'+ref)
        add('CE',torch.nn.functional.cross_entropy(roles['fp16']['logits'].double(),raw[1]['_label_']),
            torch.nn.functional.cross_entropy(roles[ref]['logits'].double(),raw[1]['_label_']),.002,.002,pair='fp16_vs_'+ref)
    return checks

def math_check():
    model=nonzero_clone(build_model(trim=False,checkpointed=False),618).double().eval()
    raw=base.fixtures.batch(2,65,seed=618);xs=values(raw,torch.device('cpu'),torch.float64);xs[1].requires_grad_();geo=geometry(xs[2])
    params={n:p.detach().clone().requires_grad_() for n,p in model.named_parameters()};params.update(dict(model.named_buffers()))
    with fixed_geometry(model,geo):actual=model(*xs)
    features=xs[1].detach().clone().requires_grad_();reference,_=O.full(features,xs[3][:,0],params,geo.double())
    objective=torch.arange(1,11,dtype=torch.float64)/10
    ga=torch.autograd.grad((actual*objective).sum(),(*model.parameters(),xs[1]))
    gr=torch.autograd.grad((reference*objective).sum(),(*[params[n] for n,_ in model.named_parameters()],features))
    checks=dict(geometry=compare(geo,O.geometry(xs[2]),rtol=2e-5,atol=2e-6),logits=compare(actual,reference,rtol=1e-8,atol=1e-10),input_gradient=compare(ga[-1],gr[-1],rtol=1e-7,atol=1e-9),
        gradients={name:compare(a,b,rtol=1e-7,atol=1e-9) for (name,_),a,b in zip(model.named_parameters(),ga,gr)})
    active=[n for (n,_),g in zip(model.named_parameters(),gr) if float(g.norm())>1e-12]
    from part_ev_reciprocal_refinement.core_checks import checks as core
    core_result=core()
    return dict(state=weights(model),inputs=cpu(xs),geometry=geo.cpu(),actual=actual.detach(),reference=reference.detach(),
        actual_gradients={n:g.detach() for (n,_),g in zip(model.named_parameters(),ga)},reference_gradients={n:g.detach() for (n,_),g in zip(model.named_parameters(),gr)},
        input_gradient=ga[-1].detach(),reference_input_gradient=gr[-1].detach(),core=core_result),dict(checks=checks,active=active,active_tensors=len(active),core_completed=True)

def learning(device):
    from part_ev_fullscale.checkpoint import seed_everything
    from part_ev_fullscale.optimizer import build_optimizer
    from part_ev_reciprocal_refinement import runtime as R
    from .probe_runtime import step
    seed_everything(101);model=build_model(trim=False).to(device)
    opt=build_optimizer(model,recipe());scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda')
    initial=weights(model);raw=base.fixtures.learning_batch();xs,y=R.tensors(raw,device);history=[];active=set();first=None;first_precision=None
    while len(history)<64 and sum(1-r['skipped'] for r in history)<16:
        row=step(model,opt,scaler,xs,y,len(history),amp=device.type=='cuda',audit=len(history)==0)
        if first is None:first=cpu(row['diagnostics']);first_precision=cpu(row['precision'])
        for name,p in model.named_parameters():
            if p.grad is not None and bool(p.grad.isfinite().all()) and float(p.grad.norm())>0:active.add(name)
        history.append({k:v for k,v in row.items() if k not in ('diagnostics','refinement_statistics','precision')})
    current=weights(model);model.eval();same=deepcopy(initial)
    for name,b in model.named_buffers():same[name]=b.detach().cpu().clone()
    with torch.no_grad():
        after=torch.nn.functional.cross_entropy(model(*xs).float(),y)
        model.load_state_dict(same);before=torch.nn.functional.cross_entropy(model(*xs).float(),y)
        model.load_state_dict(current)
    successes=sum(1-r['skipped'] for r in history)
    from part_ev_reciprocal_refinement.health import validate_sample
    motions=[sum(validate_sample(s)['motion_norms']) for s in first['blocks'].values()]
    summary=dict(passed=successes==16 and len(active)==147 and bool(after<=before*.99) and all(v>1e-12 for v in motions),
        attempts=len(history),successful_updates=successes,active_tensors=len(active),initial_loss=float(before),final_loss=float(after),same_final_bn=True)
    return dict(initial=initial,final=current,optimizer=cpu(opt.state_dict()),scaler=cpu(scaler.state_dict()),inputs=cpu(raw),first_health=first,first_precision=first_precision,history=history,active=sorted(active)),summary

def execution(device):
    from part_ev_reciprocal_refinement.precision import backward_phase,linear_inventory
    from .precision import audit_precision,validate
    from part_ev_screen.precision import model_precision
    from part_ev_reciprocal_refinement.restart import compare as exact_compare
    model=nonzero_clone(build_model(trim=False),618).to(device).train();other=deepcopy(model)
    for macro in other.mod.macros:macro.checkpointed=False
    raw=base.fixtures.batch(2,65);xs=values(raw,device);rng=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None
    roles=[];audits=[]
    for target in (model,other):
        torch.set_rng_state(rng)
        if cuda is not None:torch.cuda.set_rng_state(cuda,device)
        with audit_precision(target,expected_dtype=torch.float16 if device.type=='cuda' else torch.float32) as audit:
            with model_precision(target,device,training=device.type=='cuda'):out=target(*xs)
            bn={n:b.detach().cpu().clone() for n,b in target.named_buffers()}
            with backward_phase():out.float().square().sum().backward()
        after={n:b.detach().cpu().clone() for n,b in target.named_buffers()}
        exact_compare(bn,after,exact=True)
        roles.append(dict(logits=out.detach().cpu(),gradients=gradients(target),cpu_rng=torch.get_rng_state().clone(),
            cuda_rng=torch.cuda.get_rng_state(device) if cuda is not None else None,batchnorm=dict(after_forward=bn,after_backward=after)))
        audits.append(audit)
    checks=dict(logits=compare(roles[0]['logits'],roles[1]['logits'],rtol=2e-5,atol=2e-6),
        gradients={n:compare(g,roles[1]['gradients'][n],rtol=2e-4,atol=2e-5) for n,g in roles[0]['gradients'].items()})
    exact_compare(roles[0]['cpu_rng'],roles[1]['cpu_rng'],exact=True);exact_compare(roles[0]['cuda_rng'],roles[1]['cuda_rng'],exact=True)
    validate(audits[0],str(torch.float16 if device.type=='cuda' else torch.float32),candidate=True,inventory=linear_inventory(model),backward=True)
    return dict(inputs=cpu(raw),roles=roles,precision=audits),dict(checks=checks,checkpoint_rng=True,batchnorm_once=True,precision_audited=True)

def structural(device):
    model=build_model(trim=False,checkpointed=False).to(device).eval();xs=values(base.fixtures.batch(),device);rejected=[]
    for name,change in (('empty',lambda x:x[3].zero_()),('mask',lambda x:x.__setitem__(3,x[3].float()+.1)),('nonfinite',lambda x:x[1].fill_(float('nan')))):
        x=[v.clone() for v in xs];change(x)
        try:model(*x)
        except (ValueError,FloatingPointError):rejected.append(name)
        else:raise ValueError('Invalid input accepted: '+name)
    roles={}
    with torch.no_grad():
        for name,case in base.fixtures.structural_cases().items():
            x=[t.to(device) for t in case];geo=geometry(x[2])
            with fixed_geometry(model,geo):out=model(*x)
            if not bool(out.isfinite().all()):raise ValueError('Nonfinite structural case: '+name)
            roles[name]=dict(logits=out.detach().cpu(),geometry=geo.cpu())
    check=compare(roles['permuted']['logits'],roles['wrapped']['logits'],rtol=2e-5,atol=2e-6)
    return roles,dict(rejected=rejected,cases=sorted(roles),permutation=check)
