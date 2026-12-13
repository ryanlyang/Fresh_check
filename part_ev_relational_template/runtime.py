"""Single-GH200 locked-recipe CE/Ranger primitives for probes and production."""
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import torch
from part_ev_fullscale.checkpoint import seed_everything
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_fullscale.protocol import learning_rate
from part_ev_screen.precision import model_precision
from .config import POLICY,recipe
from .model import build_model
from .precision import audit_precision,backward_phase
from .observations import collect

STOP=False
DEADLINE=float('inf')
ATTEMPT_LIMIT=None

def stop_signal(*_):
    global STOP
    STOP=True

def stopped():
    marker=os.environ.get('EVRELATIONALTEMPLATE_STOP_FILE')
    return STOP or time.monotonic()>=DEADLINE or bool(marker and Path(marker).exists())

def log(stage,**fields):
    print(json.dumps(dict(stage=stage,**fields),allow_nan=False),flush=True)

def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)

def setup(launch):
    if (any(int(os.environ.get(k,'0'))!=0 for k in ('RANK','LOCAL_RANK'))
            or int(os.environ.get('WORLD_SIZE','1'))!=1
            or any(k.startswith(('NCCL_','TORCH_NCCL_')) for k in os.environ)):
        raise ValueError('No distributed launch/NCCL overrides allowed')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise ValueError('Exactly one visible GH200 required')
    torch.cuda.set_device(0);device=torch.device('cuda',0)
    torch.set_num_threads(launch['resources']['threads'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for name in ('SIGTERM','SIGUSR1'):
        signal.signal(getattr(signal,name),stop_signal)
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().splitlines()
    if len(driver)!=1:raise ValueError('Cannot establish one driver identity')
    gpu=dict(name=torch.cuda.get_device_name(device),capability=list(torch.cuda.get_device_capability(device)),
        total_memory=torch.cuda.get_device_properties(device).total_memory,driver=driver[0],
        cuda_rng_state_bytes=torch.cuda.get_rng_state(device).numel())
    if 'GH200' not in gpu['name']:raise ValueError('Wrong GPU model')
    return device,dict(platform='tigris',gpu=gpu,tf32=False,cudnn_benchmark=False,
                       resources=launch['resources'],global_batch=512)

def fresh(arm,device,*,trim=True,checkpointed=True):
    seed_everything(101)
    model=build_model(arm,trim=trim,checkpointed=checkpointed).to(device)
    optimizer=build_optimizer(model,recipe())
    scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda')
    return model,optimizer,scaler

def finite_state(value):
    if isinstance(value,torch.Tensor):return bool(torch.isfinite(value).all())
    if isinstance(value,dict):return all(finite_state(v) for v in value.values())
    if isinstance(value,(list,tuple)):return all(finite_state(v) for v in value)
    if isinstance(value,float):return math.isfinite(value)
    return True

def parameter_digest(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()

def fixed_batch(events=8,particles=17):
    rng=torch.Generator().manual_seed(3127+particles)
    spatial=torch.randn(events,3,particles,generator=rng)
    energy=spatial.square().sum(1,keepdim=True).sqrt()+1
    points=torch.stack((torch.linspace(-.08,.09,particles),torch.linspace(-.07,.12,particles)))[None].expand(events,-1,-1).clone()
    features=torch.randn(events,17,particles,generator=rng)
    features[:,[11,13]]=features[:,[11,13]].tanh()
    return (dict(pf_points=points,
        pf_features=features,
        pf_vectors=torch.cat((spatial,energy),1),
        pf_mask=torch.ones(events,1,particles,dtype=torch.bool)),
        {'_label_':torch.arange(events)%10},{})

def tensors(batch,device):
    return ([batch[0][k].to(device,non_blocking=True) for k in
             ('pf_points','pf_features','pf_vectors','pf_mask')],
            batch[1]['_label_'].to(device,non_blocking=True).long())

def input_health(values,labels=None):
    if len(values)!=4:raise ValueError('Four standard inputs required')
    mask=values[3]
    if (mask.ndim!=3 or mask.shape[1]!=1 or not 1<=mask.shape[2]<=128
            or any(v.shape!=(mask.shape[0],c,mask.shape[2]) for v,c in zip(values,(2,17,4,1)))
            or not bool(mask.bool().any(-1).all())
            or not all(bool(torch.isfinite(v).all()) for v in values)):
        raise ValueError('Malformed/nonfinite/empty native input')
    if not bool(((mask==0)|(mask==1)).all()):raise ValueError('Native mask must contain only zero/one')
    if bool(((values[2][:,3]<0)&mask[:,0].bool()).any()):raise ValueError('Negative valid energy; audit incompatibility')
    if labels is not None and (labels.dtype!=torch.long or labels.shape!=(mask.shape[0],) or not bool(((labels>=0)&(labels<10)).all())):
        raise ValueError('Malformed labels')

def step(model,optimizer,scaler,values,labels,index,*,audit=False,amp=True,inject_overflow=False):
    input_health(values,labels);model.train();optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:group['lr']=learning_rate(index,recipe())
    expected=torch.float16 if amp and labels.device.type=='cuda' else torch.float32
    with collect(audit or (index+1)%1000==0) as diagnostics,(
            audit_precision(model,expected_dtype=expected) if audit else nullcontext()) as precision:
        with model_precision(model,labels.device,training=amp):
            logits=model(*values)
            loss=torch.nn.functional.cross_entropy(logits.float(),labels)
        if not bool(loss.isfinite()):raise FloatingPointError('Nonfinite loss; no backward/update')
        scale=scaler.get_scale()
        with torch.profiler.record_function('backward'),backward_phase():
            scaler.scale(loss).backward()
            if inject_overflow:
                if not scaler.is_enabled():raise ValueError('Overflow probe requires an enabled scaler')
                next(p.grad for p in model.parameters() if p.grad is not None).fill_(float('inf'))
            scaler.unscale_(optimizer)
    gradients=[p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    norm=torch.stack(gradients).norm();healthy=bool(norm.isfinite())
    if not scaler.is_enabled() and not healthy:raise FloatingPointError('Nonfinite unscaled gradient')
    with torch.profiler.record_function('optimizer'):
        scaler.step(optimizer);scaler.update()
    skipped=int(scaler.get_scale()<scale)
    if not healthy and not skipped:raise FloatingPointError('Gradient overflow without scaler recovery')
    if not finite_state(dict(model.named_parameters())):raise FloatingPointError('Nonfinite master parameter')
    if diagnostics is not None and hasattr(getattr(model,'mod',None),'relational_template'):
        diagnostics.update(schema='relational_template_health_v1',trajectory='relational_template_trajectory_v1',
            gradient_overflow=not healthy,skipped=skipped,
            gradients={n:dict(norm=float(p.grad.detach().float().norm()) if bool(p.grad.isfinite().all()) else None,
                elements=p.numel(),finite=bool(p.grad.isfinite().all())) for n,p in model.named_parameters() if p.grad is not None})
        from .health import validate
        validate(diagnostics)
    return dict(attempt=index+1,loss=float(loss.detach()),skipped=skipped,scale=scaler.get_scale(),
        growth_tracker=scaler.state_dict().get('_growth_tracker',0),
        lookahead=optimizer.step_counter,learning_rate=optimizer.param_groups[0]['lr'],
        gradient_norm=float(norm) if healthy else None,precision=precision,diagnostics=diagnostics)

def replay(iterator,count):
    if type(count) is not int or count<0:raise ValueError('Invalid replay count')
    for index in range(count):
        if stopped():raise SystemExit(75)
        next(iterator)
        if (index+1)%10000==0:log('replay',batches=index+1,total=count)
