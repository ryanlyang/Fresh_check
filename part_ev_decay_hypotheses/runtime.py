"""Single-GH200 CE runtime, shared by disposable probes and fresh production."""
from contextlib import nullcontext
import json
import math
import os
import signal
import subprocess
import time
import torch
from part_ev_fullscale.checkpoint import seed_everything
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_fullscale.protocol import learning_rate
from part_ev_screen.precision import model_precision
from .precision import audit_precision
from part_ev_gpu_scaling.benchmark import tensors, fixed_batch, split_batch, parameter_digest
from .config import POLICY, recipe
from .model import build_model
from .native import build_native
from .scopes import scope
from .observations import collect

STOP=False
DEADLINE=float('inf')


def stop_signal(*_):
    global STOP
    STOP=True


def stopped():
    marker=os.environ.get('EVDH_STOP_FILE')
    return STOP or time.monotonic()>=DEADLINE or bool(marker and __import__('pathlib').Path(marker).exists())


def stopping(device,world):
    return not agree(not stopped(),device,world)


def log(stage,**fields):
    print(json.dumps(dict(stage=stage,**fields),allow_nan=False),flush=True)


def root_call(action,rank,world):
    if rank!=0 or world!=1:raise ValueError('Single-device action only')
    return action()


def all_call(action,world):
    return root_call(action,0,world)


def gather(value,world):
    if world!=1:raise ValueError('No distributed runtime in this study')
    return [value]


def agree(value,device,world):
    if world!=1:raise ValueError('No distributed runtime in this study')
    return bool(value)


def setup(launch, *, training=True):
    if launch['platform']!='tigris' or int(os.environ.get('WORLD_SIZE','1'))!=1:
        raise ValueError('Tigris single-GH200 execution only; no distributed world')
    if any(k.startswith(('NCCL_','TORCH_NCCL_')) for k in os.environ):
        raise ValueError('No NCCL overrides permitted for a one-GH200 job')
    r=launch['resources'];world=int(os.environ.get('WORLD_SIZE','1'))
    rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'))
    expected=r['gpus'] if training else 1
    if (world!=expected or not 0<=rank<world or local!=rank or not torch.cuda.is_available()
            or torch.cuda.device_count()!=expected):
        raise RuntimeError('Exactly the requested visible same-node GPUs are required')
    torch.cuda.set_device(local);device=torch.device('cuda',local)
    torch.set_num_threads(r['threads'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    for name in ('SIGTERM','SIGUSR1'): signal.signal(getattr(signal,name),stop_signal)
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True)
    drivers=set(driver.strip().splitlines())
    if len(drivers)!=1:raise ValueError('Cannot establish one NVIDIA driver identity')
    gpu=dict(name=torch.cuda.get_device_name(device),total_memory=torch.cuda.get_device_properties(device).total_memory,
             capability=list(torch.cuda.get_device_capability(device)),driver=next(iter(drivers)),
             cuda_rng_state_bytes=torch.cuda.get_rng_state(device).numel())
    gpus=gather(gpu,world)
    if len({(g['name'],g['total_memory']) for g in gpus})!=1: raise ValueError('Mismatched GPUs')
    if 'GH200' not in gpu['name'] or gpu['total_memory']<80*2**30:
        raise ValueError('Wrong GPU type/memory')
    return rank,world,device,gpu


def fresh(arm,device,world,*,trim=True,checkpointed=True,training_world=None):
    if world!=1 or training_world not in (None,1):raise ValueError('One native-BN GPU only')
    seed_everything(101)
    if arm not in ('control','decay'):raise ValueError('Unknown decay arm')
    # A compatible baseline never depends on a future candidate factory edit.
    base=(build_native(trim=trim) if arm=='control'
          else build_model(arm,trim=trim,checkpointed=checkpointed)).to(device)
    model=base
    opt=build_optimizer(base,recipe())
    scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda')
    return base,model,opt,scaler


def finite_state(value):
    if isinstance(value,torch.Tensor): return bool(torch.isfinite(value).all())
    if isinstance(value,dict): return all(finite_state(v) for v in value.values())
    if isinstance(value,(tuple,list)): return all(finite_state(v) for v in value)
    if isinstance(value,float): return math.isfinite(value)
    return True


def input_health(values,device,world):
    ok=False
    try:
        original_mask=values[3];mask=original_mask.bool()
        shape=(mask.ndim==3 and mask.shape[1]==1 and 0<mask.shape[2]<=128)
        if shape:
            healthy=mask.any(-1).all()&torch.isfinite(original_mask).all()&((original_mask==0)|(original_mask==1)).all()
            for v,c in zip(values[:3],(2,17,4)):
                shape=shape and v.shape==(mask.shape[0],c,mask.shape[2])
                healthy=healthy & torch.isfinite(v).all()
            ok=shape and bool(healthy)
    except (RuntimeError,IndexError,TypeError):ok=False
    if not agree(ok,device,world): raise ValueError('Malformed/nonfinite/empty input on at least one rank')


def step(base,model,opt,scaler,values,truth,index,world,*,audit=False,amp=True):
    device=truth.device;input_health(values,device,world)
    if not agree(truth.ndim==1 and len(truth)==len(values[0]) and bool(((truth>=0)&(truth<10)).all()),device,world):
        raise ValueError('Malformed labels')
    base.train();opt.zero_grad(set_to_none=True)
    for group in opt.param_groups: group['lr']=learning_rate(index,recipe())
    expected=torch.float16 if amp and device.type=='cuda' else torch.float32
    with collect((index+1)%1000==0) as mechanism,model_precision(base,device,training=amp), (
            audit_precision(base,expected_dtype=expected) if audit else nullcontext()) as precision:
        with scope('native'):
            logits=model(*values).float();loss=torch.nn.functional.cross_entropy(logits,truth)
    if not agree(bool(torch.isfinite(loss)),device,world): raise FloatingPointError('Nonfinite loss/health')
    old=scaler.get_scale()
    with scope('backward'):scaler.scale(loss).backward();scaler.unscale_(opt)
    norms=[p.grad.detach().float().norm() for p in base.parameters() if p.grad is not None]
    gradient_norm=torch.stack(norms).norm()
    healthy=bool(gradient_norm.isfinite())
    if not scaler.is_enabled() and not agree(healthy,device,world):
        raise FloatingPointError('Nonfinite unscaled gradient')
    with scope('optimizer'):scaler.step(opt);scaler.update()
    skipped=int(scaler.get_scale()<old)
    if not bool(torch.stack([torch.isfinite(p).all() for p in base.parameters()]).all()):
        raise FloatingPointError('Nonfinite master parameter after optimizer/skip')
    if not agree(healthy or bool(skipped),device,world): raise FloatingPointError('Gradient overflow without recovery')
    states=gather((skipped,scaler.get_scale(),opt.step_counter),world)
    if len(set(states))!=1: raise ValueError('Scaler/Lookahead ranks diverged')
    if mechanism:
        for name,p in base.named_parameters():
            if '.decay_hypotheses.' in name:
                mechanism.setdefault('parameter_activity',{})[name]=dict(
                    norm=float(p.detach().float().norm()),
                    gradient_norm=None if p.grad is None or not p.grad.isfinite().all() else float(p.grad.detach().float().norm()))
    return dict(loss=float(loss.detach()),skipped=skipped,precision=precision,
        gradient_norm=float(gradient_norm) if healthy else None,scale=scaler.get_scale(),
        lookahead=opt.step_counter,learning_rate=opt.param_groups[0]['lr'],mechanism=mechanism)


def synchronize(device,world=1):
    if world!=1:raise ValueError('Single-device synchronization only')
    if device.type=='cuda': torch.cuda.synchronize(device)


def replay(iterator,count,device,rank,world,*,root_only=False):
    for start in range(0,count,100):
        if stopping(device,world): raise SystemExit(75)
        n=min(100,count-start)
        def advance():
            for _ in range(n): next(iterator)
        if root_only: root_call(advance,rank,world)
        else: all_call(advance,world)
        if rank==0 and (start+n)%10000==0: log('replay',batches=start+n,total=count,root_only=root_only)


