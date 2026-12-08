"""Executed independent mathematical, native identity and lifecycle witnesses."""
from copy import deepcopy
import math
import torch
from part_ev_fullscale.checkpoint import seed_everything,capture_rank_state
from part_ev_state_compare.identity import state_inventory,exact_state,post_forward_state
from part_ev_state_compare.model import state_branches
from part_ev_screen.precision import model_precision
from .model import build_model,head_key
from .geometry import build_reference,describe
from .packing import pack
from .schedule import make_schedule
from .inference import infer,health
from .oracle import inside_outside,enumerate_assignments
from .config import IDENTITY_POLICY
from . import runtime as R

def compare_tensor(a,b,rtol=1e-9,atol=1e-10):
    torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
    if not a.numel():return 0.
    return float(((a.detach().double()-b.detach().double()).abs()/(atol+rtol*b.detach().double().abs())).max())

def compare_identity_outputs(candidate,control,*,control_dtype,rtol,atol):
    """Check the declared output precisions before comparing FP32 CE inputs.

    Native CUDA AMP logits are FP16; the grammar residual addition deliberately
    returns FP32, even with its zero-initialized head. This exception is local
    to native-vs-grammar logits, not a dtype waiver for gradients or other probes.
    """
    if control_dtype not in (torch.float16,torch.float32):
        raise ValueError('Unsupported native identity output dtype')
    for name,output,expected in (('control',control,control_dtype),('grammar',candidate,torch.float32)):
        if output.dtype!=expected:
            raise ValueError(f'Identity output dtype changed: {name} expected {expected}, observed {output.dtype}')
        if not bool(output.isfinite().all()):raise ValueError('Nonfinite identity output: '+name)
    return dict(output_dtypes=dict(control=str(control.dtype),grammar=str(candidate.dtype),comparison='torch.float32'),
        output_ratio=compare_tensor(candidate.float(),control.float(),rtol,atol))

def scaffold(n,kind):
    if kind=='tie':return build_reference([[1.,0,0,2.]]*n,[1]*n)
    if kind=='zero':return build_reference([[0.,0,0,0.]]*n,[1]*n)
    raw=[[1.,.03*i,.01*i,2.+i*.1] for i in range(n)]
    s=build_reference(raw,[1]*n)
    if kind=='comb' and n>1:
        T=2*n-1;vectors=[list(v) for v in raw]+[[0.]*4 for _ in range(n-1)]
        children=[[] for _ in range(T)];members=[[i] for i in range(n)]+[[] for _ in range(n-1)];parent=[-1]*T
        for i in range(n,2*n-1):
            a,b=(0,1) if i==n else (i-1,i-n+1);children[i]=[a,b];parent[a]=parent[b]=i
            members[i]=sorted(members[a]+members[b],key=lambda j:(raw[j][3],*raw[j][:3],j))
            vectors[i]=[sum(raw[j][c] for j in members[i]) for c in range(4)]
        s=describe(vectors,[True]*n,children,parent,members,T-1)
    return s

def math_checks(device,*,small=False):
    seed_everything(771);cases=[];worst=0.;grad_worst=0.
    for n in ((1,3) if small else (1,2,3,7,17,128)):
        for kind in (('random',) if small else ('random','tie','zero','comb')):
            tree=pack([scaffold(n,kind)]).to(device)
            U=torch.randn(tree['V'],2,device=device,dtype=torch.double,requires_grad=True)
            G=torch.randn(tree['I'],2,2,device=device,dtype=torch.double,requires_grad=True)
            E=torch.randn(tree['E'],2,2,device=device,dtype=torch.double,requires_grad=True)
            a=infer(U,G,E,tree);b=inside_outside(U,G,E,tree)
            references=[b]+([enumerate_assignments(U,G,E,tree)] if n<=3 else [])
            for target in references:
                for name in ('logZ','logq','lognu','logeta','logxi'):
                    worst=max(worst,compare_tensor(getattr(a,name),getattr(target,name)))
                lhs=sum(getattr(a,k).exp().square().sum() for k in ('logq','lognu','logeta','logxi'))
                rhs=sum(getattr(target,k).exp().square().sum() for k in ('logq','lognu','logeta','logxi'))
                ag=torch.autograd.grad(lhs,(U,G,E),retain_graph=True,allow_unused=True)
                bg=torch.autograd.grad(rhs,(U,G,E),retain_graph=True,allow_unused=True)
                for x,y in zip(ag,bg):
                    if x is not None and x.numel():grad_worst=max(grad_worst,compare_tensor(x,y,1e-7,1e-9))
            derivative=torch.autograd.grad(a.logZ.sum(),(U,G,E),retain_graph=True,allow_unused=True)
            for x,l in zip(derivative,(a.logq,a.logeta,a.logxi)):
                if x is not None and x.numel():grad_worst=max(grad_worst,compare_tensor(x,l.exp(),1e-7,1e-9))
            if not bool(health(a,tree)[0]):raise ValueError('Posterior consistency failed')
            # Different legal elimination order, same marginals and partition.
            s=scaffold(n,kind);old=s.schedule;s.schedule=make_schedule(old.vertices,old.edges[:max(0,old.vertices-1)],old.root,reverse_order=True)
            c=infer(U,G,E,pack([s]).to(device))
            for name in ('logZ','logq','lognu','logeta','logxi'):compare_tensor(getattr(c,name),getattr(a,name))
            cases.append(dict(n=n,kind=kind))
    tiny=pack([scaffold(3,'random')]).to(device)
    pots=(torch.randn(tiny['V'],2,device=device,dtype=torch.double,requires_grad=True),
          torch.randn(tiny['I'],2,2,device=device,dtype=torch.double,requires_grad=True),
          torch.randn(tiny['E'],2,2,device=device,dtype=torch.double,requires_grad=True))
    def fn(*args):
        p=infer(*args,tiny);return torch.cat([getattr(p,k).flatten() for k in ('logZ','logq','lognu','logeta','logxi')])
    if not torch.autograd.gradcheck(fn,pots,fast_mode=True):raise ValueError('Contraction gradcheck failed')
    readout=readout_checks(device)
    return dict(passed=True,cases=cases,inside_outside=True,brute_force=True,gradcheck=True,
        partition_gradient_marginals=True,alternate_contraction_order=True,maximum_value_ratio=worst,maximum_gradient_ratio=grad_worst,
        independent_readout=readout)

def readout_checks(device):
    from .features import GrammarHead
    from .oracle import oracle_head
    worst=0.;gradient=0.
    for n,brute in ((2,True),(3,False)):
        head=GrammarHead().to(device)
        with torch.no_grad():head.output.weight.normal_(std=.02)
        other=deepcopy(head);tree=pack([scaffold(n,'random')]).to(device)
        H=torch.randn(1,n,128,device=device,requires_grad=True);z=torch.randn(1,128,device=device,requires_grad=True)
        a=head(H,z,tree);a.square().sum().backward();hg=H.grad.clone();zg=z.grad.clone();H.grad=None;z.grad=None
        b=oracle_head(other,H,z,tree,brute=brute);b.square().sum().backward()
        worst=max(worst,compare_tensor(a,b,3e-4,1e-4));gradient=max(gradient,compare_tensor(hg,H.grad,1e-3,2e-4),compare_tensor(zg,z.grad,1e-3,2e-4))
        for p,q in zip(head.parameters(),other.parameters()):gradient=max(gradient,compare_tensor(p.grad,q.grad,1e-3,2e-4))
    return dict(passed=True,explicit_node_edge_pools=True,brute_marginal_readout=True,inside_outside_readout=True,
        maximum_output_ratio=worst,maximum_gradient_ratio=gradient)

def geometry_checks():
    from .backend import ACTIVE_BACKEND
    from .native_smoke import run
    backend=ACTIVE_BACKEND.get()
    if backend is None or 'content_hash' not in backend.identity:raise ValueError('Real admitted C++ backend required')
    result=run(backend.library.path)
    from .packing_verification import run as packing_probe
    return dict(passed=True,backend_sha256=backend.identity['content_hash'],native=result,
        packing=packing_probe(backend.library),
        **{k:result[k] for k in ('permutation','child_exchange','near_ties','duplicates','holes','immutable_outputs')})

def activate_native(model):
    with torch.no_grad():
        for state in state_branches(model):state.output.normal_(std=.02)

def activate(model):
    activate_native(model)
    if hasattr(model.mod,'shower_grammar'):
        with torch.no_grad():model.mod.shower_grammar.output.weight.normal_(std=.02)

def identity(device,*,amp=False):
    seed_everything(101);control=build_model('control',trim=False).to(device)
    seed_everything(101);candidate=build_model(trim=False).to(device);layout=state_inventory(control)
    common=lambda model:{k:v for k,v in model.state_dict().items() if not head_key(k)}
    exact_state(common(candidate),common(control),layout);activate_native(control)
    candidate.load_state_dict(dict(candidate.state_dict(),**control.state_dict()))
    outputs=[];states=[];rng=[];grads=[];values,y=R.tensors(R.fixed_batch(10,17),device)
    for model in (control,candidate):
        seed_everything(991);model.train()
        with model_precision(model,device,training=amp):
            out=model(*values);torch.nn.functional.cross_entropy(out.float(),y).backward()
        outputs.append(out.detach());states.append(deepcopy(common(model)));rng.append(capture_rank_state(model))
        grads.append({n:p.grad.detach().clone() for n,p in model.named_parameters() if not head_key(n) and p.grad is not None})
    from .restart import compare
    compare(rng[0],rng[1],exact=True)
    vr,va=(2e-3,2e-3) if amp else (1e-5,1e-6);gr,ga=(1e-2,1e-3) if amp else (1e-4,1e-5)
    output=compare_identity_outputs(outputs[1],outputs[0],
        control_dtype=torch.float16 if amp and device.type=='cuda' else torch.float32,rtol=vr,atol=va)
    result=dict(passed=True,amp=amp,initial_exact=True,native_rng_exact=True,native_state_active=True,
        shared_gradient_tensors=len(grads[0]),**output,
        gradient_ratio=max(compare_tensor(grads[1][k],grads[0][k],gr,ga) for k in grads[0]),
        post_forward_state=post_forward_state(states[1],states[0],layout,IDENTITY_POLICY))
    candidate.mod.geometry_executor.shutdown();return result

def active_parity(device,*,amp=False):
    from .backend import OracleBackend
    seed_everything(101);fast=build_model(trim=False).to(device);activate(fast)
    seed_everything(101);slow=build_model(trim=False,backend=OracleBackend()).to(device)
    slow.load_state_dict(fast.state_dict());slow.mod.shower_grammar.inference=inside_outside
    xs,y=R.tensors(R.fixed_batch(2,7),device);ys=[];gs=[]
    for model in (slow,fast):
        seed_everything(883);model.train()
        with model_precision(model,device,training=amp):
            out=model(*xs);torch.nn.functional.cross_entropy(out.float(),y).backward()
        ys.append(out.detach());gs.append({n:p.grad for n,p in model.named_parameters()})
    vr,va=(2e-3,2e-3) if amp else (3e-4,1e-4);gr,ga=(1e-2,1e-3) if amp else (1e-3,2e-4)
    output=compare_tensor(ys[1],ys[0],vr,va);worst=0.;active=[]
    for name,g in gs[1].items():
        if g is None or gs[0][name] is None or not bool(g.isfinite().all()):raise ValueError('Missing gradient '+name)
        worst=max(worst,compare_tensor(g,gs[0][name],gr,ga))
        if head_key(name):
            if not bool(g.abs().max()>0):raise ValueError('Dead grammar gradient '+name)
            active.append(name)
    for model in (slow,fast):model.mod.geometry_executor.shutdown()
    return dict(passed=True,amp=amp,independent_geometry_and_inside_outside=True,active_parameters=active,
        gradient_tensors=len(gs[1]),maximum_output_ratio=output,maximum_gradient_ratio=worst)

def overlap(device):
    """Same compiled backend, synchronous vs primary overlap, active backward."""
    from .backend import ACTIVE_BACKEND
    backend=ACTIVE_BACKEND.get();models=[];results=[];gradients=[];fingerprints=[]
    for synchronous in (True,False):
        seed_everything(101);model=build_model(trim=False).to(device);activate(model)
        model.mod.geometry_executor.synchronous=synchronous;model.mod.geometry_executor.audit_fingerprint=True;models.append(model)
        seed_everything(880);a,_=R.tensors(R.fixed_batch(2,17),device);b,_=R.tensors(R.fixed_batch(2,9),device)
        a[3][1,0,1::2]=False;model.eval()
        x=model(*a);first=model.mod.geometry_executor.last_fingerprint;y=model(*b)
        (x.square().mean()+y.square().mean()).backward();results.append(torch.cat((x.detach(),y.detach())))
        fingerprints.append((first,model.mod.geometry_executor.last_fingerprint))
        gradients.append({n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None})
        model.mod.geometry_executor.drain()
    if fingerprints[0]!=fingerprints[1]:raise ValueError('Async scaffold differs from same-binary synchronous reference')
    output=compare_tensor(results[0],results[1],3e-4,1e-4)
    gradient=max(compare_tensor(gradients[0][n],gradients[1][n],1e-3,2e-4) for n in gradients[0])
    for model in models:model.mod.geometry_executor.shutdown()
    return dict(passed=True,same_compiled_backend=True,backend_sha256=backend.identity['content_hash'],
        two_forward_backward=True,scaffold_exact=True,output_ratio=output,gradient_ratio=gradient)

def boundaries(device,*,amp=False):
    model=build_model(trim=False).to(device).eval();activate(model);ns=[1,2,3,4,16,17,63,64,65,97,128]
    for n in ns:
        xs,_=R.tensors(R.fixed_batch(2,n),device)
        if n>2:xs[3][1,0,1::2]=False
        model.zero_grad(set_to_none=True)
        with model_precision(model,device,training=amp):
            a=model(*xs);b=model(*xs);(a.float().square().mean()+b.float().square().mean()).backward()
        if not bool(a.isfinite().all()):raise ValueError('Nonfinite boundary output')
        if n>1 and any(p.grad is None or not bool(p.grad.isfinite().all()) for p in model.parameters()):raise ValueError('Boundary gradient')
    xs,_=R.tensors(R.fixed_batch(3,17),device);order=torch.randperm(17,device=device)
    with torch.no_grad(),model_precision(model,device,training=amp):
        a=model(*xs);b=model(*(v[:,:,order] for v in xs));c=model(*(v[:1] for v in xs))
    r,t=(2e-3,2e-3) if amp else (3e-4,1e-4);compare_tensor(b,a,r,t);compare_tensor(c,a[:1],r,t)
    calls={};hooks=[];modules={'trimmer':model.mod.trimmer,'embed':model.mod.embed,'pairs':model.mod.pair_embed,'fc':model.mod.fc}
    modules.update({f'block{i}':v for i,v in enumerate(model.mod.blocks)});modules.update({f'class{i}':v for i,v in enumerate(model.mod.cls_blocks)})
    for name,module in modules.items():
        def count(_m,_a,_v,name=name):calls[name]=calls.get(name,0)+1
        hooks.append(module.register_forward_hook(count))
    try:
        with torch.no_grad(),model_precision(model,device,training=amp):model(*xs)
    finally:
        for h in hooks:h.remove()
    if calls!={k:1 for k in modules}:raise ValueError('Native call count changed')
    def fail(*_):raise RuntimeError('injected head failure')
    hook=model.mod.shower_grammar.register_forward_pre_hook(fail)
    try:
        try:model(*xs)
        except RuntimeError as exc:
            if str(exc)!='injected head failure':raise
        else:raise ValueError('Failure injection missing')
    finally:hook.remove()
    executor=model.mod.geometry_executor;executor.drain()
    if executor.active is not None or model._state_pair_cache.stem is not None or any(b.attn._bias is not None for b in model.mod.blocks):raise ValueError('Forward buffers leaked')
    executor.shutdown()
    return dict(passed=True,amp=amp,multiplicities=ns,two_forwards=True,backward_lifetimes=True,
        permutation=True,batch_isolation=True,exception_cleanup=True,native_calls=calls)

def learning(device):
    model,opt,scaler=R.fresh('grammar',device,trim=False)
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
            if maxima[n]<=0 or (n.endswith('output.weight') and update<=0):raise ValueError('Dead learning tensor '+n)
            records.append(dict(name=n,gradient_max=maxima[n],maximum_update=update))
    return model,opt,scaler,dict(passed=True,attempts=len(history),successful_updates=16,parameters=records,history=history)

def overflow_probe(model,opt,scaler,device):
    from part_ev_screen.data import batch_fingerprint
    if device.type!='cuda':scaler=torch.amp.GradScaler('cpu',enabled=True)
    counter=opt.step_counter;before=[p.detach().clone() for p in model.parameters()]
    handle=model.mod.shower_grammar.output.weight.register_hook(lambda g:torch.full_like(g,float('inf')))
    raw=R.fixed_batch(10,7);xs,y=R.tensors(raw,device)
    try:first=R.step(model,opt,scaler,xs,y,0,amp=device.type=='cuda')
    finally:handle.remove()
    if first['skipped']!=1 or opt.step_counter!=counter or any(not torch.equal(a,b) for a,b in zip(before,model.parameters())):raise ValueError('Overflow advanced optimizer')
    other=R.fixed_batch(10,8);xs,y=R.tensors(other,device);second=R.step(model,opt,scaler,xs,y,1,amp=device.type=='cuda')
    if second['skipped']:raise ValueError('Next finite update failed')
    return dict(passed=True,cuda_amp=device.type=='cuda',skipped=1,optimizer_unchanged_on_skip=True,next_successful=True,
                attempts=2,consumed_batches=2,different_inputs=batch_fingerprint(raw)!=batch_fingerprint(other))

def failures(device):
    model,opt,scaler=R.fresh('grammar',device,trim=False)
    with torch.no_grad():model.mod.shower_grammar.unary.bias.fill_(float('inf'))
    xs,y=R.tensors(R.fixed_batch(4,7),device);before=[p.detach().clone() for p in model.parameters()]
    try:R.step(model,opt,scaler,xs,y,0,amp=device.type=='cuda')
    except FloatingPointError:pass
    else:raise ValueError('Pre-tanh failure hidden by zero correction')
    if opt.step_counter or any(not torch.equal(a,b) for a,b in zip(before,model.parameters())):raise ValueError('Forward failure advanced optimizer')
    model.mod.geometry_executor.shutdown()
    return dict(passed=True,pre_tanh_overflow_rejected=True,zero_output_no_bypass=True,rejected_before_backward=True,optimizer_not_advanced=True)
