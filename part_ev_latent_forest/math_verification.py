"""Executable mathematical admission evidence independent of forest production."""
import torch
from .inference import infer
from .oracle import enumerate_forests,reference_core
from .head import LatentForestHead
from .fixtures import core as head_fixture
from .potentials import graph
from .readout import pool

KEYS=('log_partition','p','e','u','joint','m','variance','distinct','entropy','moment','nodes','root_message','local_message')

def comparison(actual,reference,rtol=1e-8,atol=1e-10):
    a=actual.detach().double().cpu().flatten();b=reference.detach().double().cpu().flatten()
    if a.shape!=b.shape or not a.numel() or not bool(torch.isfinite(a).all()&torch.isfinite(b).all()):raise ValueError('Malformed forest comparison')
    ratio=(a-b).abs()/(atol+rtol*b.abs());i=int(ratio.argmax())
    row=dict(actual=float(a[i]),reference=float(b[i]),maximum_error=float((a-b).abs().max()),
        maximum_tolerance_ratio=float(ratio[i]),rtol=rtol,atol=atol,elements=a.numel())
    if row['maximum_tolerance_ratio']>1:raise ValueError('Independent forest reference bound: '+str(row))
    return row

def primitive(n,seed=717):
    gen=torch.Generator().manual_seed(seed+n)
    return (torch.randn(n*(n-1)//2,generator=gen,dtype=torch.float64,requires_grad=True),
        torch.randn(n,generator=gen,dtype=torch.float64,requires_grad=True),
        torch.randn(n,32,generator=gen,dtype=torch.float64).tanh().requires_grad_(),
        torch.randn(n,16,generator=gen,dtype=torch.float64).tanh().requires_grad_())

def matrix(logw,n):
    ids=torch.triu_indices(n,n,1,device=logw.device);w=logw.new_zeros(n,n).index_put(tuple(ids),logw.exp())
    return w+w.T

def evaluate(args,device,*,oracle=False):
    logw,logq,v,f=args
    if oracle:return enumerate_forests(matrix(logw,len(logq)),logq.exp(),v,f)
    w=matrix(logw.to(device),len(logq));q=logq.to(device).exp()
    row=infer(w[None],q[None],torch.ones(1,len(q),dtype=torch.bool,device=device),v.to(device)[None],f.to(device)[None])
    return {k:x[0] if isinstance(x,torch.Tensor) else x for k,x in row.items()}

def objective(r):return r['nodes'].sin().sum()*.19+r['moment'].square().sum()+.17*r['entropy']+.13*r['variance']+.07*r['distinct']

def property_checks(device):
    args=primitive(3);logw,logq,v,f=[x.to(device) for x in args];w=matrix(logw,3)[None];q=logq.exp()[None]
    valid=torch.ones(1,3,dtype=torch.bool,device=device)
    run=lambda ww,qq:infer(ww,qq,valid,v[None],f[None])
    base=run(w,q);scales=[]
    for c in (1e-80,1e80):
        result=run(w*c,q*c)
        scales.append(dict(scale=c,values={k:comparison(result[k],base[k]) for k in ('p','e','u','joint','entropy','nodes','moment')}))
    separate=dict(edge_mean=float(run(w*10,q)['m'].detach()),base_mean=float(base['m'].detach()),root_mean=float(run(w,q*10)['m'].detach()))
    if not separate['edge_mean']<separate['base_mean']<separate['root_mean']:raise ValueError('Wrong edge/root scaling semantics')
    weak,strong=run(w*1e-9,q),run(w*1e3,q)
    limits=dict(weak_mean=float(weak['m'].detach()),strong_mean=float(strong['m'].detach()),
        weak_variance=float(weak['variance'].detach()),weak_entropy=float(weak['entropy'].detach()),strong_entropy=float(strong['entropy'].detach()))
    if not (1<limits['strong_mean']<separate['base_mean']<limits['weak_mean']<=3
            and abs(limits['weak_variance'])<1e-6 and abs(limits['weak_entropy'])<1e-6 and limits['strong_entropy']>0):
        raise ValueError('Weak/strong connectivity or rooted entropy interpretation failed')
    z=torch.tensor(1.,dtype=torch.float64,device=device,requires_grad=True)
    pgf=(run(w,q*z)['log_partition']-base['log_partition']).exp().sum()
    first=torch.autograd.grad(pgf,z,create_graph=True)[0];second=torch.autograd.grad(first,z)[0]
    pgf_proof=dict(mean=comparison(first,base['m'].sum()),factorial=comparison(second,base['distinct'].sum()))
    # Forbidden/disconnected and edgeless cases retain all nonuniform roots.
    disconnected=w.clone();disconnected[:,2,:]=0;disconnected[:,:,2]=0
    rows=[]
    for ww,count in ((disconnected,2),(torch.zeros_like(w),3)):
        actual=infer(ww,q,valid,v[None],f[None],components=count)
        oracle=enumerate_forests(ww[0].cpu(),q[0].cpu(),v.cpu(),f.cpu())
        rows.append({k:comparison(actual[k][0],oracle[k]) for k in KEYS})
    # Exact masked-padded primitive, including poisoned unused values/gradients.
    positions=torch.tensor([0,2,4],device=device);mask=torch.tensor([[True,False,True,False,True]],device=device)
    ww=torch.full((1,5,5),float('nan'),dtype=torch.float64,device=device);qq=torch.full((1,5),float('nan'),dtype=torch.float64,device=device)
    vv=torch.full((1,5,32),float('nan'),dtype=torch.float64,device=device);ff=torch.full((1,5,16),float('nan'),dtype=torch.float64,device=device)
    ww[0,positions[:,None],positions[None,:]]=w[0];qq[0,positions]=q[0];vv[0,positions]=v;ff[0,positions]=f
    tensors=[x.detach().requires_grad_() for x in (ww,qq,vv,ff)]
    masked=infer(tensors[0],tensors[1],mask,tensors[2],tensors[3]);gradient=torch.autograd.grad(objective(masked).sum(),tensors)
    masks=(mask[:,:,None]&mask[:,None,:],mask,mask[...,None].expand_as(vv),mask[...,None].expand_as(ff))
    if any(not bool(g.isfinite().all()) or bool((g[~m]!=0).any()) for g,m in zip(gradient,masks)):
        raise ValueError('Padding gradient or poison leakage')
    mask_proof=dict(moment=comparison(masked['moment'],base['moment']),zero_invalid_gradients=True,
        dummy_roots=int(masked['p'][~mask].count_nonzero()))
    # Every specified boundary length; uniform duplicates give repeated spectra.
    lengths=[]
    for n in (1,2,3,7,17,63,64,65,97,128):
        g=torch.Generator().manual_seed(519+n)
        a=torch.randn(2,n,16,generator=g,dtype=torch.float64).to(device)
        x=torch.randn(2,n,4,generator=g,dtype=torch.float64).to(device);x[...,2:]=x[...,2:].tanh()
        x[:,0]=x[:,-1];a[:,0]=a[:,-1]
        roots=torch.linspace(-50,50,n,device=device,dtype=torch.float64)[None].expand(2,-1)
        alpha=torch.tensor([-100.,100.],device=device,dtype=torch.float64);theta=torch.tensor([-100.,0.,100.],device=device,dtype=torch.float64)
        valid0=torch.ones(2,n,dtype=torch.bool,device=device);values=a.new_zeros(2,n,32);feature=a.new_zeros(2,n,16)
        weights,roots0,alpha0=graph(a,roots,alpha,theta,x,valid0)
        original=infer(weights,roots0,valid0,values,feature,primary=True,alpha=alpha0)
        order=torch.arange(n-1,-1,-1,device=device)
        wp,qp,ap=graph(a[:,order],roots[:,order],alpha,theta,x[:,order],valid0)
        swapped=infer(wp,qp,valid0,values[:,order],feature[:,order],primary=True,alpha=ap)
        periodic=x.clone();periodic[...,1]+=2*torch.pi
        wt,qt,at=graph(a,roots,alpha,theta,periodic,valid0)
        lengths.append(dict(n=n,permutation=comparison(swapped['scalars'],original['scalars']),
            periodic=comparison(wt,weights),alpha_min=float(alpha0.min()),alpha_max=float(alpha0.max())))
    # Independent final pooling sums, not an invocation of the same reducer.
    g=v[None];p=base['p'];actual=pool(g,p,valid)
    expected=torch.cat((sum(g[:,i] for i in range(3))/3,
        sum(p[:,i,None]*g[:,i] for i in range(3))/sum(p[:,i,None] for i in range(3))),-1)
    oracle=enumerate_forests(w[0].cpu(),q[0].cpu(),v.cpu(),f.cpu())
    difference=float((oracle['joint']-oracle['different_component']).abs().max().detach())
    if difference<=1e-6 or not bool((oracle['e'][torch.triu(torch.ones(3,3,dtype=torch.bool),1)]>0).all()):
        raise ValueError('Root/component or acyclic/marginal distinction fixture failed')
    return dict(common_scales=scales,separate_scales=separate,limits=limits,pgf=pgf_proof,disconnected=rows,
        masking=mask_proof,lengths=lengths,pool=comparison(actual,expected),root_component_difference=difference,
        marginal_triangle=True)

def math_checks(device=None,*,small=False):
    device=torch.device('cpu') if device is None else device;cases=[]
    for n in range(1,6):
        args=primitive(n);actual=evaluate(args,device);reference=evaluate(args,torch.device('cpu'),oracle=True)
        proofs={k:comparison(actual[k],reference[k]) for k in KEYS}
        gradients={}
        if n>1:
            ga=torch.autograd.grad(objective(actual),args,retain_graph=True)
            gb=torch.autograd.grad(objective(reference),args,retain_graph=True)
            gradients={str(i):comparison(a,b,1e-7,1e-9) for i,(a,b) in enumerate(zip(ga,gb))}
        cases.append(dict(n=n,states=reference['states'],values=proofs,gradients=gradients,
            operands=dict(w=matrix(args[0],n).detach().tolist(),q=args[1].exp().detach().tolist(),v=args[2].detach().tolist(),f=args[3].detach().tolist()),
            actual_statistics={k:actual[k].detach().cpu().tolist() for k in KEYS}))
    # Complete head VJPs include every projection, gauge, geometry and context.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101);head=LatentForestHead(checkpointed=False).double().to(device)
        with torch.no_grad():head.output.weight.normal_(std=.02);head.root_score.weight.normal_(std=.1);head.alpha_score.weight.normal_(std=.05)
    inputs=[x.to(device).requires_grad_(x.is_floating_point()) for x in head_fixture(particles=3)]
    variables=list(head.parameters())+inputs[:3]
    fast=head.forward_details(*inputs)[0];slow=head.forward_details(*inputs,core_fn=reference_core)[0]
    ga=torch.autograd.grad(fast.square().sum(),variables,retain_graph=True);gb=torch.autograd.grad(slow.square().sum(),variables)
    head_proof=dict(value=comparison(fast,slow),gradients={n:comparison(a,b,1e-7,1e-9)
        for n,a,b in zip([n for n,_ in head.named_parameters()]+['hidden','context_input','processed'],ga,gb)})
    args=primitive(3);args=(torch.zeros_like(args[0],requires_grad=True),torch.zeros_like(args[1],requires_grad=True),*args[2:])
    fn=lambda *v:objective(evaluate(v,device))
    passed=torch.autograd.gradcheck(fn,args,eps=1e-6,rtol=1e-3,atol=1e-5,fast_mode=True)
    gradients=torch.autograd.grad(fn(*args),args)
    directions=[torch.linspace(-.2,.4,x.numel(),dtype=x.dtype).reshape_as(x) for x in args]
    exact=sum((g*d).sum() for g,d in zip(gradients,directions));directional=[]
    for eps in (1e-4,1e-5,1e-6):
        estimate=(fn(*[x+eps*d for x,d in zip(args,directions)])-fn(*[x-eps*d for x,d in zip(args,directions)]))/(2*eps)
        comparison(estimate,exact,1e-3,1e-5)
        directional.append(dict(step=eps,analytic=float(exact.detach()),estimate=float(estimate.detach()),error=float((estimate-exact).abs().detach())))
    return dict(passed=True,version='latent_forest_math_v1',execution=device.type,enumeration=cases,
        head=head_proof,gradcheck=bool(passed),directional=directional,properties=property_checks(device))
