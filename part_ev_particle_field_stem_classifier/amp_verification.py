"""Actual AMP and both CE/cotangent derivative banks, with unchanged model math."""
from pathlib import Path
import json
import torch
from torch.nn import functional as F
from . import amp_policy as A,forward_policy as P,fixtures,oracle
from .model import build_model,inventory
from .runtime import parameter_digest
from part_ev_screen.precision import model_precision

def fixture_inventory():
    rows=[]
    for n,seed in A.CASES:
        inputs={k:v.numpy() for k,v in zip(('ordinary','momentum','valid'),fixtures.core(2,n,dtype=torch.float32,seed=seed))}
        rows.append(dict(n=n,seed=seed,input_sha256=A.input_digest(inputs)))
    return rows

def case(device,*,n,seed,root,identity,emulate_cpu=False):
    if root is None or identity is None:raise ValueError('AMP v3 requires raw packet destination and bound proof identity')
    if device.type=='cpu' and not emulate_cpu:raise ValueError('CPU FP16 emulation must be explicitly labelled')
    model=build_model(trim=False,checkpointed=False).to(device).eval()
    if parameter_digest(model)!=identity['initial_parameter_sha256']:raise ValueError('AMP initializer differs from prepared identity')
    x,p,m=(v.to(device) for v in fixtures.core(2,n,dtype=torch.float32,seed=seed))
    params={name:v.detach().double().clone().requires_grad_() for name,v in model.named_parameters()}
    reference=oracle.model(x.double(),p.double(),m,params)
    P.native_backend()
    with torch.autocast('cpu',dtype=torch.float16) if device.type=='cpu' else model_precision(model,device,training=True):
        actual=model.forward_core(x,p,m)
    fp32=model.forward_core(x,p,m);weights=torch.arange(1,11,device=device,dtype=torch.float32)[None]/10
    inputs={key:value.detach().cpu().numpy() for key,value in zip(('ordinary','momentum','valid'),(x,p,m))}
    fixture=dict(n=n,seed=seed,input_sha256=A.input_digest(inputs));gradients={o:{} for o in A.OBJECTIVES};losses={}
    labels=torch.tensor([0,9],device=device)
    for role,logits,parameters in (('amp',actual,tuple(model.parameters())),('fp32',fp32,tuple(model.parameters())),('fp64',reference,tuple(params.values()))):
        value=logits if role=='fp64' else logits.float()
        cotangent=torch.autograd.grad((value*weights.to(value.dtype)).sum(),parameters,retain_graph=True)
        loss=F.cross_entropy(value,labels);ce=torch.autograd.grad(loss,parameters)
        losses[role]=loss.detach().cpu().numpy()
        for objective,values in (('cotangent',cotangent),('cross_entropy',ce)):
            gradients[objective][role]={name:g.detach().cpu().numpy() for name,g in zip(params,values)}
    logits={key:value.detach().cpu().numpy() for key,value in zip(('amp','fp32','fp64'),(actual,fp32,reference))}
    entries=inventory(model);packet=A.write_packet(root,identity,entries,inputs,logits,losses,gradients,fixture)
    P.native_backend()
    return A.reconstruct(root,packet,identity,entries,fixture)

def active(device,*,root,identity,emulate_cpu=False):
    cases=[case(device,n=n,seed=seed,root=root,identity=identity,emulate_cpu=emulate_cpu) for n,seed in A.CASES]
    execution='cpu_fp16_emulation' if device.type=='cpu' else 'actual_A100_local' if identity['platform']=='sporc' else 'gh200'
    row=A.aggregate(cases,execution,identity['initial_parameter_sha256'])
    path=A.owned(root,(Path(A.relative_file(identity,*A.CASES[0])).parent/'summary.json').as_posix())
    with path.open('x',encoding='utf-8') as stream:json.dump(row,stream,indent=2,allow_nan=False)
    if not row['passed']:
        failures=[f"n={c['fixture']['n']}:{name}" for c in cases for name in c['failures']]
        raise ValueError('AMP v3 failed; forward/reference/active-route gates remain blocking; '+str(failures)+'; raw evidence: '+str(path))
    return row
