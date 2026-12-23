"""Executable independent mathematics, finite differences and CE/Ranger learning."""
from copy import deepcopy
from pathlib import Path
import torch
from . import fixtures,oracle as O,packets as Q
from .model import build_model
from .pairs import PairEncoder
from .config import PARITY,AMP_GRADIENT_POLICY

def values(raw,device,dtype=torch.float32):
    return [raw[0][k].to(device=device,dtype=torch.bool if k=='pf_mask' else dtype).detach() for k in ('pf_points','pf_features','pf_vectors','pf_mask')]

def weights(model):return {n:v.detach().cpu().clone() for n,v in model.state_dict().items()}

def gradients(model):
    row={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
    if len(row)!=595:raise ValueError('Inactive/unobserved parameter tensor')
    return row

def math_checks(device=None,*,packet_root=None,small=False):
    device=torch.device('cpu');torch.set_num_threads(min(torch.get_num_threads(),4))
    model=build_model(trim=False,checkpointed=False).double().eval()
    raw=fixtures.batch(2,65,seed=618);v=values(raw,device,torch.float64);geo=PairEncoder.geometry(v[2],v[3][:,0])
    parameters={n:p.detach().clone().requires_grad_() for n,p in model.named_parameters()}
    parameters.update({n:b.clone() for n,b in model.named_buffers()})
    a,states,fused=model.forward_core(*v,return_states=True,fixed_geometry=geo)
    b,refs,ref_fused=O.full(*v[:3],v[3][:,0],parameters,geo)
    checks={'logits':Q.close(a,b,rtol=1e-8,atol=1e-10),'fusion':Q.close(fused,ref_fused,rtol=1e-8,atol=1e-10)}
    for i,(x,y) in enumerate(zip(states,refs)):checks[f'stage{i}']=Q.close(x,y,rtol=1e-8,atol=1e-10)
    w=torch.arange(1,11,dtype=torch.float64)/10
    ga=torch.autograd.grad((a*w).sum(),tuple(model.parameters()))
    gb=torch.autograd.grad((b*w).sum(),tuple(parameters[n] for n,_ in model.named_parameters()))
    active=[]
    for (n,_),x,y in zip(model.named_parameters(),ga,gb):
        checks[n]=Q.close(x,y,rtol=1e-7,atol=1e-9)
        if float(x.norm())>1e-12:active.append(n)
    if len(active)!=595:raise ValueError('Independent fixture has dead parameter tensors')
    # Explicit primitive gradcheck uses independently generated inputs and fixed maps.
    h=torch.randn(1,1,4,64,dtype=torch.float64,generator=torch.Generator().manual_seed(817),requires_grad=True)
    prefix='stages.0.family'
    ref_fun=lambda x:O.family(x,parameters,prefix)
    fun=lambda x:model.stages[0].family(x,torch.ones(x.shape[:2],dtype=torch.bool))
    # Fast mode still performs analytic/random-direction finite difference checks.
    gradcheck=torch.autograd.gradcheck(fun,(h,),eps=1e-6,atol=1e-5,rtol=1e-3,fast_mode=True)
    gradcheck=gradcheck and torch.autograd.gradcheck(ref_fun,(h,),eps=1e-6,atol=1e-5,rtol=1e-3,fast_mode=True)
    generator=torch.Generator().manual_seed(718)
    ph=torch.randn(1,3,4,64,dtype=torch.float64,generator=generator,requires_grad=True)
    pz=torch.randn(1,3,3,64,dtype=torch.float64,generator=generator,requires_grad=True)
    pb=torch.randn(1,8,3,3,dtype=torch.float64,generator=generator,requires_grad=True)
    particle=lambda hh,zz,bb:model.stages[0].particle(hh,zz,bb,torch.ones(1,3,dtype=torch.bool),checkpointed=False)
    gradcheck=gradcheck and torch.autograd.gradcheck(particle,(ph,pz,pb),eps=1e-6,atol=1e-5,rtol=1e-3,fast_mode=True)
    direction=torch.randn(h.shape,dtype=h.dtype,generator=torch.Generator().manual_seed(901));direction/=direction.norm()
    loss=fun(h).square().sum();derivative=(torch.autograd.grad(loss,h)[0]*direction).sum()
    directional=[]
    for step in (1e-4,1e-5,1e-6):
        fd=(fun(h+step*direction).square().sum()-fun(h-step*direction).square().sum())/(2*step)
        Q.close(fd,derivative,rtol=1e-3,atol=1e-5)
        directional.append(dict(step=step,actual=float(fd.detach()),reference=float(derivative)))
    result=dict(passed=True,execution='cpu_fp64_independent',checks=checks,active=active,
                primitive_gradcheck=gradcheck,primitive_gradchecks=['family_production','family_reference','particle_production'],
                directional=directional,parameters=2539618,gradient_tensors=595,case_n=65,case_seed=618)
    if packet_root is not None:
        result['packet']=Q.save(packet_root,'probes/math/full_fp64.pt',dict(inputs=[x.cpu() for x in v],
            state=weights(model),actual=a.detach(),reference=b.detach(),
            actual_gradients={n:x.detach() for (n,_),x in zip(model.named_parameters(),ga)},
            reference_gradients={n:x.detach() for (n,_),x in zip(model.named_parameters(),gb)},
            actual_states=[x.detach() for x in states],reference_states=[x.detach() for x in refs],
            actual_fused=fused.detach(),reference_fused=ref_fused.detach()),limit=64*2**20)
    return result

def forward_bank(device,*,amp=False,packet_root=None):
    model=build_model(trim=False).to(device).eval();cases=[];geometries={}
    for seed in AMP_GRADIENT_POLICY['forward_seeds']:
        for n in AMP_GRADIENT_POLICY['forward_lengths']:
            raw=fixtures.batch(2,n,seed=seed);v=values(raw,device)
            geo=PairEncoder.geometry(v[2],v[3][:,0]);key=f'n{n}_s{seed}'
            geometries[key]=(geo[0].cpu(),tuple(t.cpu() for t in geo[1]),geo[2])
            with torch.no_grad():
                ref=model.forward_core(*v,fixed_geometry=geo).float()
                with torch.autocast(device.type,dtype=torch.float16,enabled=amp):actual=model.forward_core(*v,fixed_geometry=geo).float()
            for a,b in zip(actual,ref):Q.close(a,b,rtol=.002,atol=.002,norm=True)
            labels=raw[1]['_label_'].to(device)
            ce=torch.nn.functional.cross_entropy(actual,labels);ce_ref=torch.nn.functional.cross_entropy(ref,labels)
            Q.close(ce,ce_ref,rtol=.002,atol=.002)
            row=dict(n=n,seed=seed,geometry_key=key,actual=actual.cpu(),reference=ref.cpu(),labels=labels.cpu(),ce=ce.cpu(),ce_reference=ce_ref.cpu(),inputs=[x.cpu() for x in v])
            if packet_root is not None:
                row=Q.save(packet_root,f'probes/forward/n{n}_s{seed}.pt',row,limit=256*2**10)
            cases.append(row)
    shared=None if packet_root is None else Q.save(packet_root,'probes/numerical_state.pt',dict(state=weights(model),geometries=geometries),limit=128*2**20)
    return cases,shared

def active(device,*,amp=False,packet_root=None,identity=None):
    if amp and device.type!='cuda':raise ValueError('AMP admission requires actual CUDA')
    from .precision import audit_precision
    model=build_model(trim=False).to(device).eval()
    shared=weights(model);rows=[];union=set()
    for n,seed in AMP_GRADIENT_POLICY['gradient_cases']:
        raw=fixtures.batch(2,n,seed=seed);outputs={};grads={};input_gradients={};precision=None
        # Every precision role gets identical native FP32 geometry.
        geo=PairEncoder.geometry(values(raw,device)[2],raw[0]['pf_mask'][:,0].to(device))
        for role in (('fp16','fp32','fp64') if amp else ('fp32','fp64')):
            m=build_model(trim=False,checkpointed=False).to(device)
            m.load_state_dict(shared);m.eval()
            if role=='fp64':m=m.double()
            v=values(raw,device,torch.float64 if role=='fp64' else torch.float32)
            for t in v[:3]:t.requires_grad_()
            with torch.autocast(device.type,dtype=torch.float16,enabled=role=='fp16'):
                logits=m.forward_core(*v,fixed_geometry=geo)
                objective=(logits*torch.arange(1,11,device=device,dtype=logits.dtype)/10).sum()
            objective.backward();outputs[role]=logits.detach().cpu();grads[role]=gradients(m)
            input_gradients[role]={key:t.grad.detach().cpu().clone() for key,t in zip(('points','features','vectors'),v[:3])}
        Q.compare_gradients(grads['fp32'],grads['fp64'],context=f'n={n} seed={seed} fp32 vs fp64')
        for name,g in grads['fp64'].items():
            if float(g.norm())>1e-12:union.add(name)
        for a,b in zip(outputs['fp32'],outputs['fp64']):Q.close(a.double(),b.double(),rtol=2e-5,atol=2e-6)
        if amp:
            for role in ('fp32','fp64'):
                Q.compare_gradients(grads['fp16'],grads[role],amp=True,context=f'n={n} seed={seed} fp16 vs {role}')
        for key in input_gradients['fp32']:
            Q.close(input_gradients['fp32'][key].double(),input_gradients['fp64'][key].double(),rtol=2e-4,atol=2e-5)
            if amp:
                for role in ('fp32','fp64'):Q.close(input_gradients['fp16'][key].double(),input_gradients[role][key].double(),rtol=.01,atol=.001,norm=True)
        row=dict(n=n,seed=seed,outputs=outputs,gradients=grads,input_gradients=input_gradients,inputs=values(raw,torch.device('cpu')),
                 geometry=(geo[0].cpu(),tuple(t.cpu() for t in geo[1]),geo[2]))
        if packet_root is not None:row=Q.save(packet_root,f'probes/gradients/n{n}_s{seed}.pt',row,limit=48*2**20)
        rows.append(row)
    if len(union)!=595:raise ValueError('Gradient fixture bank missing active tensors')
    result=dict(passed=True,amp=amp,execution='gh200' if device.type=='cuda' else 'cpu',binding=identity,
                parameters=2539618,gradient_tensors=595,active=sorted(union),cases=rows)
    if amp:result['forward_cases'],result['shared_state']=forward_bank(device,amp=True,packet_root=packet_root)
    return result

def learning(device,*,packet_root=None):
    from . import runtime as R
    from part_ev_screen.precision import model_precision
    model,opt,scaler=R.fresh('candidate',device,trim=False);initial=weights(model)
    raw=fixtures.learning_batch();v,y=R.tensors(raw,device);history=[];active=set()
    while len(history)<64 and sum(1-r['skipped'] for r in history)<16:
        row=R.step(model,opt,scaler,v,y,len(history),amp=device.type=='cuda',audit=len(history)==0)
        for name,p in model.named_parameters():
            if p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0:active.add(name)
        history.append(row)
    if sum(1-r['skipped'] for r in history)!=16 or len(active)!=595:raise ValueError('Fixture did not learn with every intended path')
    model.eval();current=weights(model)
    with torch.no_grad(),model_precision(model,device,training=False):
        trained=torch.nn.functional.cross_entropy(model(*v).float(),y)
        same_bn=deepcopy(initial)
        for n,b in model.named_buffers():same_bn[n]=b.detach().cpu().clone()
        model.load_state_dict(same_bn);before=torch.nn.functional.cross_entropy(model(*v).float(),y)
        model.load_state_dict(current)
    if trained>before*.99:raise ValueError(f'Ranger learning fixture failed: {float(before)} -> {float(trained)}')
    result=dict(passed=True,attempts=len(history),successful_updates=16,
        initial_loss=float(before),final_loss=float(trained),same_final_bn=True,active=sorted(active),history=history)
    if packet_root is not None:result['packet']=Q.save(packet_root,'probes/learning.pt',dict(initial=initial,final=current,inputs=values(raw,torch.device('cpu')),labels=y.cpu()),limit=24*2**20)
    return model,opt,scaler,result

def execution(device,*,packet_root=None,shared_ref=None):
    from . import runtime as R
    from .precision import audit_precision,backward_phase
    model=build_model(trim=False).to(device).train();other=deepcopy(model);other.checkpointed=False
    initial_sha=R.parameter_digest(model)
    raw=fixtures.batch(2,65);v,y=R.tensors(raw,device);rng=torch.get_rng_state().clone()
    cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None
    from part_ev_screen.precision import model_precision
    results=[];bn_witnesses=[]
    for target in (model,other):
        torch.set_rng_state(rng)
        if cuda is not None:torch.cuda.set_rng_state(cuda,device)
        with audit_precision(target,expected_dtype=torch.float16 if device.type=='cuda' else torch.float32) as observed:
            with model_precision(target,device,training=device.type=='cuda'):out=target(*v)
            counts={n:int(b.num_batches_tracked) for n,b in target.named_modules() if isinstance(b,torch.nn.BatchNorm1d)}
            before={n:b.detach().cpu().clone() for n,b in target.named_buffers() if n.startswith('pair.')}
            with backward_phase():out.float().square().sum().backward()
        if counts!={n:int(b.num_batches_tracked) for n,b in target.named_modules() if isinstance(b,torch.nn.BatchNorm1d)}:raise ValueError('Recompute advanced BN')
        results.append((out.detach(),gradients(target),torch.get_rng_state().clone(),torch.cuda.get_rng_state(device) if cuda is not None else None,observed))
        bn_witnesses.append(dict(after_forward=before,after_backward={n:b.detach().cpu().clone() for n,b in target.named_buffers() if n.startswith('pair.')}))
    Q.close(results[0][0],results[1][0],rtol=2e-5,atol=2e-6)
    for n in results[0][1]:Q.close(results[0][1][n],results[1][1][n],rtol=2e-4,atol=2e-5)
    if not torch.equal(results[0][2],results[1][2]) or (cuda is not None and not torch.equal(results[0][3],results[1][3])):raise ValueError('Recompute changed RNG')
    result=dict(passed=True,checkpoint_rng=True,batchnorm_once=True,query_chunk=32,precision=results[0][4],initial_parameter_sha256=initial_sha)
    if packet_root is not None:
        if shared_ref is None:raise ValueError('Shared numerical proof required')
        result['packet']=Q.extend_numerical_state(packet_root,shared_ref,dict(inputs=values(raw,torch.device('cpu')),
          initial_parameter_sha256=initial_sha,
          roles=[dict(logits=r[0].cpu(),gradients=r[1],cpu_rng=r[2],cuda_rng=r[3],batchnorm=bn) for r,bn in zip(results,bn_witnesses)]))
    return result

def failures(device,*,packet_root=None,mass_policy=None,identity=None):
    m=build_model(trim=False).to(device).eval();raw=fixtures.batch();v=values(raw,device);cases=[]
    for name,change in [('empty',lambda x:x[3].zero_()),('mask',lambda x:x.__setitem__(3,x[3].float()+.1)),('nonfinite',lambda x:x[1].fill_(float('nan')))]:
        x=[t.clone() for t in v];change(x)
        try:m(*x)
        except (ValueError,FloatingPointError):cases.append(name)
        else:raise ValueError('Invalid input accepted')
    structural={}
    with torch.no_grad():
        for name,inputs in fixtures.structural_cases().items():
            x=[t.to(device) for t in inputs];geo=PairEncoder.geometry(x[2],x[3][:,0])
            output=m.forward_core(*x,fixed_geometry=geo)
            if not bool(output.isfinite().all()):raise ValueError('Nonfinite structural case: '+name)
            structural[name]=dict(logits=output.cpu(),geometry=(geo[0].cpu(),tuple(t.cpu() for t in geo[1]),geo[2]))
            if mass_policy is not None:
                from part_ev_native_mass.capture import capture
                structural[name]['mass_witness']=capture(x[2],x[3],geo,version=mass_policy,
                    binding=dict(identity,purpose='structural_mass',case=name),packed=True)
    for name in ('permuted','poisoned'):Q.close(structural[name]['logits'],structural['wrapped']['logits'],rtol=2e-5,atol=2e-6)
    result=dict(passed=True,cases=cases,structural_cases=list(structural))
    if mass_policy is not None:result.update(mass_policy=mass_policy,binding=identity)
    if packet_root is not None:result['packet']=Q.save(packet_root,'probes/input_structure.pt',structural,limit=8*2**20)
    return result
