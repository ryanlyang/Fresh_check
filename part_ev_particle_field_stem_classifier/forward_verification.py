"""Forward-only native execution on the frozen fresh numerical population."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from part_ev_screen.precision import model_precision
from . import forward_policy as P,amp_policy as A,fixtures,oracle
from .model import build_model
from .runtime import parameter_digest
from .precision import audit_precision

def fixture_inventory():
    rows=[]
    for n,seed in P.CASES:
        inputs={k:v.numpy() for k,v in zip(('ordinary','momentum','valid'),fixtures.core(2,n,dtype=torch.float32,seed=seed))}
        rows.append(dict(n=n,seed=seed,input_sha256=A.input_digest(inputs)))
    return rows

def case(device,*,n,seed,root,identity,linears,emulate_cpu=False):
    if root is None or identity is None:raise ValueError('Fresh qualification requires a raw packet root and identity')
    if device.type=='cpu' and not emulate_cpu:raise ValueError('CPU FP16 emulation requires an explicit label')
    model=build_model(seed=101,trim=False,checkpointed=False).to(device).eval()
    if parameter_digest(model)!=identity['initial_parameter_sha256']:raise ValueError('Fresh forward initializer differs from preparation')
    x,p,m=(v.to(device) for v in fixtures.core(2,n,dtype=torch.float32,seed=seed))
    with torch.enable_grad(),torch.autocast(device.type,enabled=False):fp32=model.forward_core(x,p,m).detach()
    before=P.native_backend()
    with audit_precision(model,expected_dtype=torch.float16) as precision:
        with torch.enable_grad(),(torch.autocast('cpu',dtype=torch.float16) if device.type=='cpu' else model_precision(model,device,training=True)):
            actual=model.forward_core(x,p,m).detach()
    after=P.native_backend()
    outputs={'amp':actual,'fp32':fp32}
    if n in P.ORACLE_LENGTHS:
        with torch.no_grad(),torch.autocast(device.type,enabled=False):
            params={name:value.detach().double() for name,value in model.named_parameters()}
            outputs['fp64']=oracle.model(x.double(),p.double(),m,params)
    labels=torch.tensor([0,9],device=device)
    losses={role:F.cross_entropy(value if role=='fp64' else value.float(),labels).detach().cpu().numpy() for role,value in outputs.items()}
    inputs={key:value.detach().cpu().numpy() for key,value in zip(('ordinary','momentum','valid'),(x,p,m))}
    logits={key:value.detach().cpu().numpy() for key,value in outputs.items()}
    if parameter_digest(model)!=identity['initial_parameter_sha256'] or any(v.grad is not None for v in model.parameters()):
        raise ValueError('Forward-only qualification changed model state or populated gradients')
    fixture=dict(n=n,seed=seed,input_sha256=A.input_digest(inputs))
    packet=P.write_packet(root,identity,inputs,logits,losses,dict(backend_before=before,backend_after=after,precision=precision),fixture)
    return P.reconstruct(root,packet,identity,fixture,linears)

def qualify(device,*,root,identity,linears,emulate_cpu=False):
    cases=[case(device,n=n,seed=seed,root=root,identity=identity,linears=linears,emulate_cpu=emulate_cpu) for n,seed in P.CASES]
    execution='cpu_fp16_emulation' if device.type=='cpu' else 'actual_A100_local' if identity['platform']=='sporc' else 'gh200'
    row=P.aggregate(cases,identity,execution)
    path=A.owned(root,(Path(P.relative_file(identity,*P.CASES[0])).parent/'summary.json').as_posix())
    with path.open('x',encoding='utf-8') as stream:json.dump(row,stream,indent=2,allow_nan=False)
    if not row['passed']:
        failures=[f"n={c['fixture']['n']},seed={c['fixture']['seed']}:{name}" for c in cases for name in c['failures']]
        raise ValueError('Fresh forward qualification failed; keep production blocked and do not retune frozen constants; '+str(failures)+'; evidence: '+str(path))
    return row
