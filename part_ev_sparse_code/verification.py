"""Independent finite-program, all-route gradient, learning and execution proofs."""
from contextlib import contextmanager
from copy import deepcopy
import torch
from torch.nn import functional as F
from . import fixtures,oracle as O,packets as Q
from .model import build_model,nonzero_clone

def values(raw,device,dtype=torch.float32):
    return [raw[0][k].to(device=device,dtype=torch.bool if k=='pf_mask' else dtype).detach() for k in ('pf_points','pf_features','pf_vectors','pf_mask')]
def weights(m):return {n:p.detach().cpu().clone() for n,p in m.state_dict().items()}
def gradients(m):
    result={n:p.grad.detach().cpu().clone() for n,p in m.named_parameters() if p.grad is not None}
    if len(result)!=293:raise ValueError('Complete293 gradient tensor inventory')
    return result

def geometry(vectors):
    from weaver.nn.model.ParticleTransformer import pairwise_lv_fts
    with torch.no_grad(),torch.autocast(vectors.device.type,enabled=False):
        n=vectors.shape[-1];i,j=torch.tril_indices(n,n,device=vectors.device)
        return pairwise_lv_fts(vectors.float()[:,:,i],vectors.float()[:,:,j],num_outputs=4)

@contextmanager
def fixed_geometry(model,raw):
    pair=model.mod.pair_embed.reference;original=pair.pairwise_lv_fts
    pair.pairwise_lv_fts=lambda x,y:raw.to(device=x.device,dtype=x.dtype)
    try:yield
    finally:pair.pairwise_lv_fts=original

def math_checks(device=None,*,packet_root=None,small=False):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    model=nonzero_clone(build_model(trim=False,checkpointed=False),618).double().eval()
    raw=fixtures.batch(2,65,seed=618);v=values(raw,torch.device('cpu'),torch.float64);geo=geometry(v[2])
    physical=Q.close(geo,O.geometry(v[2]),rtol=2e-5,atol=2e-6)
    params={n:p.detach().clone().requires_grad_() for n,p in model.named_parameters()}
    params.update({n:b.clone() for n,b in model.named_buffers()})
    with fixed_geometry(model,geo):actual=model(*v)
    reference,_=O.full(v[1],v[3][:,0],params,geo.double())
    checks={'logits':Q.close(actual,reference,rtol=1e-8,atol=1e-10)}
    objective=torch.arange(1,11,dtype=torch.float64)/10
    ga=torch.autograd.grad((actual*objective).sum(),tuple(model.parameters()))
    gr=torch.autograd.grad((reference*objective).sum(),tuple(params[n] for n,_ in model.named_parameters()))
    active=[]
    for (name,_),a,b in zip(model.named_parameters(),ga,gr):
        checks[name]=Q.close(a,b,rtol=1e-7,atol=1e-9)
        if float(b.norm())>1e-12:active.append(name)
    if len(active)!=293:raise ValueError('Inactive intended finite-program parameter tensor')
    result=dict(passed=True,execution='cpu_fp64_independent',case_n=65,case_seed=618,state_clone_seed=618,
      parameters=2327478,gradient_tensors=293,checks=checks,active=sorted(active),physical=physical)
    from .core_checks import checks as core_checks
    result['core']=core_checks(packet_root=packet_root)
    if packet_root is not None:
        result['packet']=Q.save(packet_root,'probes/math/full_fp64.pt',dict(state=weights(model),inputs=v,geometry=geo,
          actual=actual.detach(),reference=reference.detach(),actual_gradients={n:g for (n,_),g in zip(model.named_parameters(),ga)},
          reference_gradients={n:g for (n,_),g in zip(model.named_parameters(),gr)}),limit=64*2**20)
    return result

def fp16_probe_backward(model,loss):
    """Fixed scale for this diagnostic only. No scaler, updates or retries."""
    from .config import AMP_GRADIENT_POLICY
    scale=AMP_GRADIENT_POLICY['fp16_probe_loss_scale']
    (loss*scale).backward()
    scaled=gradients(model)
    return {k:v/scale for k,v in scaled.items()},dict(scale=scale,scaled=scaled)

def active(device,*,amp=False,packet_root=None,identity=None,geometry_policy=None):
    if amp and device.type!='cuda':raise ValueError('Actual CUDA required')
    cases=[];active_names=set()
    from .config import AMP_GRADIENT_POLICY as POLICY
    for n,seed in POLICY['gradient_cases']:
        raw=fixtures.batch(2,n,seed=seed);geo=geometry(values(raw,device)[2]);outputs={};grads={};samples={};numeric={}
        for role in (('fp16','fp32','fp64') if amp else ('fp32','fp64')):
            model=nonzero_clone(build_model(trim=False,checkpointed=False),seed).to(device).eval()
            if role=='fp64':model=model.double()
            v=values(raw,device,torch.float64 if role=='fp64' else torch.float32)
            from part_ev_screen.precision import model_precision
            from .observations import collect
            with collect() as observed,fixed_geometry(model,geo),model_precision(model,device,training=role=='fp16'):
                logits=model(*v);loss=(logits*torch.arange(1,11,device=device,dtype=torch.float64 if role=='fp64' else torch.float32)/10).sum()
            if role=='fp16':
                grads[role],probe=fp16_probe_backward(model,loss)
            else:
                loss.backward();grads[role]=gradients(model)
            outputs[role]=logits.detach().cpu()
            samples[role]=observed['blocks']
        for name,g in grads['fp64'].items():
            if float(g.norm())>1e-12:active_names.add(name)
        sample_ref=Q.save(packet_root,f'probes/math/codes_n{n}_s{seed}.pt',samples,limit=32*2**20) if packet_root is not None else samples
        activity={role:{str(i):dict(t1_sign_changes=int(((samples[role][str(i)]['t1']>0)!=(samples['fp64'][str(i)]['t1']>0)).sum()),
          t2_sign_changes=int(((samples[role][str(i)]['t2']>0)!=(samples['fp64'][str(i)]['t2']>0)).sum()),
          cast_activity_changes=int(((samples[role][str(i)]['returned']>0)!=(samples['fp64'][str(i)]['returned']>0)).sum()))
          for i in range(8)} for role in samples}
        row=dict(n=n,seed=seed,inputs=values(raw,torch.device('cpu')),geometry=geo.cpu(),outputs=outputs,gradients=grads,
                 coding_samples=sample_ref,numerical_diagnostics=numeric,code_active_set_changes=activity)
        if geometry_policy is not None:
            from part_ev_native_geometry.capture import capture
            row['geometry_witness']=capture(values(raw,device)[2],geo,version=geometry_policy,
                binding=dict(identity,purpose='gradient',n=n,seed=seed))
        if amp:row['fp16_probe']=probe
        path=f'probes/gradients/n{n}_s{seed}.pt'
        case=f'n={n} seed={seed}'
        try:
            numeric['fp32_vs_fp64']=Q.compare_gradients(grads['fp32'],grads['fp64'],context=f'{case} fp32_vs_fp64')
            if amp:
                for role in ('fp32','fp64'):
                    key='fp16_vs_'+role
                    numeric[key]=Q.compare_gradients(grads['fp16'],grads[role],amp=True,context=f'{case} {key}')
                    for a,b in zip(outputs['fp16'],outputs[role]):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
        except ValueError as exc:
            if packet_root is None:raise
            # Use the same bounded slot for diagnosis. A failed case never returns a proof.
            row.update(failure=str(exc),binding=identity)
            Q.save(packet_root,path,row,limit=48*2**20)
            raise ValueError(f'{exc} (failed fixture saved in {path})') from exc
        cases.append(Q.save(packet_root,path,row,limit=48*2**20) if packet_root is not None else row)
    result=dict(passed=True,amp=amp,execution='gh200' if device.type=='cuda' else 'cpu',binding=identity,
      parameters=2327478,gradient_tensors=293,active=sorted(active_names),cases=cases)
    if geometry_policy is not None:result['geometry_policy']=geometry_policy
    if amp:result['forward_cases'],result['shared_state']=forward_bank(device,amp=True,packet_root=packet_root,
        geometry_policy=geometry_policy,identity=identity)
    return result

def forward_bank(device,*,amp=False,packet_root=None,geometry_policy=None,identity=None):
    from .config import AMP_GRADIENT_POLICY as POLICY
    model=build_model(trim=False).to(device).eval();cases=[];shared={};witnesses={}
    for seed in POLICY['forward_seeds']:
        for n in POLICY['forward_lengths']:
            raw=fixtures.batch(2,n,seed=seed);v=values(raw,device);geo=geometry(v[2]);key=f'n{n}_s{seed}'
            shared[key]=geo.cpu();outputs={}
            if geometry_policy is not None:
                from part_ev_native_geometry.capture import capture
                witnesses[key]=capture(v[2],geo,version=geometry_policy,
                    binding=dict(identity,purpose='forward',n=n,seed=seed))
            for role in ('fp32','fp64','fp16') if amp else ('fp32','fp64'):
                m=build_model(trim=False).to(device).eval()
                if role=='fp64':m=m.double()
                x=values(raw,device,torch.float64 if role=='fp64' else torch.float32)
                from part_ev_screen.precision import model_precision
                with torch.no_grad(),fixed_geometry(m,geo),model_precision(m,device,training=role=='fp16'):out=m(*x)
                outputs[role]=out.cpu()
            labels=raw[1]['_label_']
            if amp:
                for role in ('fp32','fp64'):
                    for a,b in zip(outputs['fp16'],outputs[role]):Q.close(a.double(),b.double(),rtol=.002,atol=.002,norm=True)
                    Q.close(F.cross_entropy(outputs['fp16'].double(),labels),F.cross_entropy(outputs[role].double(),labels),rtol=.002,atol=.002)
            row=dict(n=n,seed=seed,inputs=values(raw,torch.device('cpu')),geometry_key=key,outputs=outputs,labels=labels)
            cases.append(Q.save(packet_root,f'probes/forward/{key}.pt',row,limit=256*2**10) if packet_root is not None else row)
    pool=dict(state=weights(model),geometries=shared)
    if geometry_policy is not None:pool['geometry_witnesses']=witnesses
    ref=None if packet_root is None else Q.save(packet_root,'probes/numerical_state.pt',pool,limit=128*2**20)
    return cases,ref

def learning(device,*,packet_root=None):
    from . import runtime as R
    from part_ev_screen.precision import model_precision
    model,opt,scaler=R.fresh('candidate',device,trim=False);initial=weights(model)
    raw=fixtures.learning_batch();v,y=R.tensors(raw,device);history=[];active=set();first_health=None
    while len(history)<64 and sum(1-r['skipped'] for r in history)<16:
        row=R.step(model,opt,scaler,v,y,len(history),amp=device.type=='cuda',audit=len(history)==0)
        if first_health is None:
            first_health=row['diagnostics']
            from .health import validate_sample
            if any(validate_sample(s)['offdiagonal_code_difference_norm']<=1e-12 for s in first_health['blocks'].values()):raise ValueError('No nonzero cross-atom feedback in fixed learning fixture')
        for name,p in model.named_parameters():
            if p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0:active.add(name)
        history.append({k:v for k,v in row.items() if k not in ('diagnostics','coding_occupancy','precision')})
    if sum(1-r['skipped'] for r in history)!=16 or len(active)!=293:raise ValueError('Fixture learning/active paths')
    model.eval();current=weights(model)
    with torch.no_grad(),model_precision(model,device,training=False):
        after=F.cross_entropy(model(*v).float(),y);same=deepcopy(initial)
        for n,b in model.named_buffers():same[n]=b.detach().cpu().clone()
        model.load_state_dict(same);before=F.cross_entropy(model(*v).float(),y);model.load_state_dict(current)
    if after>before*.99:raise ValueError(f'Fixed Ranger fixture did not learn: {float(before)} -> {float(after)}')
    result=dict(passed=True,attempts=len(history),successful_updates=16,same_final_bn=True,
      initial_loss=float(before),final_loss=float(after),active=sorted(active),history=history)
    if packet_root is not None:result['packet']=Q.save(packet_root,'probes/learning.pt',dict(initial=initial,final=current,inputs=values(raw,torch.device('cpu')),labels=y.cpu(),first_health=first_health),limit=24*2**20)
    return model,opt,scaler,result

def execution(device,*,packet_root=None,shared_ref=None):
    from . import runtime as R
    from .precision import audit_precision,backward_phase
    from part_ev_screen.precision import model_precision
    model=build_model(trim=False).to(device).train();other=deepcopy(model)
    for b in other.mod.blocks:b.checkpointed=False
    initial=R.parameter_digest(model);raw=fixtures.batch(2,65);v,y=R.tensors(raw,device)
    rng=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None
    roles=[];precision=None
    for target in (model,other):
        torch.set_rng_state(rng)
        if cuda is not None:torch.cuda.set_rng_state(cuda,device)
        with audit_precision(target,expected_dtype=torch.float16 if device.type=='cuda' else torch.float32) as observed:
            with model_precision(target,device,training=device.type=='cuda'):out=target(*v)
            bn={n:b.detach().cpu().clone() for n,b in target.named_buffers()}
            with backward_phase():out.float().square().sum().backward()
        after={n:b.detach().cpu().clone() for n,b in target.named_buffers()}
        from .restart import compare
        compare(bn,after,exact=True)
        roles.append(dict(logits=out.detach().cpu(),gradients=gradients(target),cpu_rng=torch.get_rng_state().clone(),
          cuda_rng=torch.cuda.get_rng_state(device) if cuda is not None else None,batchnorm=dict(after_forward=bn,after_backward=after)))
        if precision is None:precision=observed
    Q.close(roles[0]['logits'],roles[1]['logits'],rtol=2e-5,atol=2e-6)
    for name in roles[0]['gradients']:Q.close(roles[0]['gradients'][name],roles[1]['gradients'][name],rtol=2e-4,atol=2e-5)
    compare(roles[0]['cpu_rng'],roles[1]['cpu_rng'],exact=True);compare(roles[0]['cuda_rng'],roles[1]['cuda_rng'],exact=True)
    result=dict(passed=True,checkpoint_rng=True,batchnorm_once=True,query_chunk=64,precision=precision,initial_parameter_sha256=initial)
    if packet_root is not None:
        if shared_ref is None:raise ValueError('Shared raw numerical pool required')
        result['packet']=Q.extend_numerical_state(packet_root,shared_ref,dict(inputs=values(raw,torch.device('cpu')),
          initial_parameter_sha256=initial,roles=roles))
    return result

def failures(device,*,packet_root=None,geometry_policy=None,identity=None,mass_policy=None):
    model=build_model(trim=False).to(device).eval();v=values(fixtures.batch(),device);negative=[]
    for name,change in [('empty',lambda x:x[3].zero_()),('mask',lambda x:x.__setitem__(3,x[3].float()+.1)),('nonfinite',lambda x:x[1].fill_(float('nan')))]:
        x=[t.clone() for t in v];change(x)
        try:model(*x)
        except (ValueError,FloatingPointError):negative.append(name)
        else:raise ValueError('Invalid native input accepted')
    result={}
    with torch.no_grad():
        for name,case in fixtures.structural_cases().items():
            x=[t.to(device) for t in case];geo=geometry(x[2])
            with fixed_geometry(model,geo):out=model(*x)
            if not out.isfinite().all():raise ValueError('Invalid structural output')
            result[name]=dict(logits=out.cpu(),geometry=geo.cpu())
            if geometry_policy is not None:
                from part_ev_native_geometry.capture import capture
                result[name]['geometry_witness']=capture(x[2],geo,version=geometry_policy,
                    binding=dict(identity,purpose='structural',case=name))
            if mass_policy is not None:
                from part_ev_native_mass.capture import capture as mass_capture
                result[name]['mass_witness']=mass_capture(x[2],x[3],geo,version=mass_policy,
                    binding=dict(identity,purpose='structural_mass',case=name))
    Q.close(result['permuted']['logits'],result['wrapped']['logits'],rtol=2e-5,atol=2e-6)
    row=dict(passed=True,cases=negative,structural_cases=list(result))
    if geometry_policy is not None:row.update(geometry_policy=geometry_policy,binding=identity)
    if mass_policy is not None:row.update(mass_policy=mass_policy,binding=identity)
    if packet_root is not None:row['packet']=Q.save(packet_root,'probes/input_structure.pt',result,limit=8*2**20)
    return row
