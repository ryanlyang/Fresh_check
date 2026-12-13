"""Actual AMP execution and bounded raw evidence; model computation is unchanged."""
from pathlib import Path
import json
import torch
from . import amp_policy as A,fixtures,oracle
from .model import build_model,inventory
from .runtime import parameter_digest
from part_ev_screen.precision import model_precision

def fixture_inventory():
    rows=[]
    for n,seed in A.CASES:
        x,p,m=fixtures.core(2,n,dtype=torch.float32,seed=seed)
        arrays={k:v.numpy() for k,v in zip(('ordinary','momentum','valid'),(x,p,m))}
        rows.append(dict(n=n,seed=seed,input_sha256=A.input_digest(arrays)))
    return rows

def case(device,*,n,seed,root,identity,emulate_cpu=False):
    if root is None or identity is None:raise ValueError('AMP v2 requires a raw packet destination and bound proof identity')
    if device.type=='cpu' and not emulate_cpu:raise ValueError('CPU FP16 emulation must be explicitly labelled')
    model=build_model(trim=False,checkpointed=False).to(device).eval()
    if parameter_digest(model)!=identity['initial_parameter_sha256']:raise ValueError('AMP initializer differs from prepared checkpoint identity')
    x,p,m=fixtures.core(2,n,dtype=torch.float32,seed=seed);x=x.to(device);p=p.to(device);m=m.to(device)
    params={name:v.detach().double().clone().requires_grad_() for name,v in model.named_parameters()}
    reference=oracle.forward(x.double(),p.double(),m,params,heads=8,depth=12)
    with torch.autocast('cpu',dtype=torch.float16) if device.type=='cpu' else model_precision(model,device,training=True):
        actual=model.forward_core(x,p,m)
    fp32=model.forward_core(x,p,m);weights=torch.arange(1,11,device=device,dtype=torch.float32)[None]/10
    ga=torch.autograd.grad((actual.float()*weights).sum(),tuple(model.parameters()))
    gb=torch.autograd.grad((fp32.float()*weights).sum(),tuple(model.parameters()))
    gc=torch.autograd.grad((reference*weights.double()).sum(),tuple(params.values()))
    inputs={key:value.detach().cpu().numpy() for key,value in zip(('ordinary','momentum','valid'),(x,p,m))}
    fixture=dict(n=n,seed=seed,input_sha256=A.input_digest(inputs))
    gradients={role:{name:value.detach().cpu().numpy() for name,value in zip(params,values)}
        for role,values in zip(('amp','fp32','fp64'),(ga,gb,gc))}
    logits={key:value.detach().cpu().numpy() for key,value in zip(('amp','fp32','fp64'),(actual,fp32,reference))}
    entries=inventory(model);packet=A.write_packet(root,identity,entries,inputs,logits,gradients,fixture)
    return A.reconstruct(root,packet,identity,entries,fixture)

def active(device,*,root,identity,emulate_cpu=False):
    cases=[case(device,n=n,seed=seed,root=root,identity=identity,emulate_cpu=emulate_cpu) for n,seed in A.CASES]
    execution='cpu_fp16_emulation' if device.type=='cpu' else 'actual_A100_local' if identity['platform']=='sporc' else 'gh200'
    row=A.aggregate(cases,execution,identity['initial_parameter_sha256'])
    # Preserve all cases/failing legacy paths even if an unchanged check fails.
    relative=Path(A.relative_file(identity,*A.CASES[0])).parent/'summary.json'
    path=A.owned(root,relative.as_posix())
    with path.open('x',encoding='utf-8') as stream:json.dump(row,stream,indent=2,allow_nan=False)
    if not row['passed']:
        failures=[f"n={c['fixture']['n']}:{name}" for c in cases for name in c['failures']]
        raise ValueError('AMP v2 qualification failed; original forward/reference/active-route gates remain blocking; '+str(failures)+'; evidence: '+str(path))
    return row
