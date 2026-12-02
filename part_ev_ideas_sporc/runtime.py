"""Task-explicit CE/DDP utilities; shared by probes and fresh production."""
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import hashlib
import math
import os
import signal
import socket
import subprocess
import time
import torch
import torch.distributed as dist
from part_ev_fullscale.checkpoint import seed_everything
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_fullscale.protocol import learning_rate
from part_ev_screen.precision import model_precision
from part_ev_gpu_scaling.benchmark import gather, agree, tensors, fixed_batch, split_batch, parameter_digest

from types import SimpleNamespace


def create(ctx):
    r=SimpleNamespace(STOP=False,DEADLINE=float('inf'))
    POLICY,recipe=ctx.config.POLICY,ctx.config.recipe
    build_model=ctx.model.build_model
    build_native=lambda **kw:build_model('control',**kw)
    audit_precision=ctx.precision.audit_precision
    collect,scope=ctx.observations.collect,ctx.scopes.scope

    def stop_signal(*_):
        r.STOP=True


    def stopped():
        marker=os.environ.get('EVIDEAS_STOP_FILE')
        return r.STOP or time.monotonic()>=r.DEADLINE or bool(marker and __import__('pathlib').Path(marker).exists())


    def stopping(device,world):
        return not agree(not stopped(),device,world)


    def log(stage,**fields):
        print(json.dumps(dict(stage=stage,**fields),allow_nan=False),flush=True)


    def root_call(action,rank,world):
        if world==1:
            try:payload=(True,action())
            except Exception as e:payload=(False,f'{type(e).__name__}: {e}')
        else:
            # Root-only validation/5M CPU metrics may outlast a process-group timeout.
            # Peers must exchange bounded heartbeats, not park inside one NCCL
            # broadcast until all root work finishes. The action is rank-local and
            # owns its own precision/no-grad contexts; no model work runs on peers.
            with ThreadPoolExecutor(max_workers=1) as executor:
                future=executor.submit(action) if rank==0 else None
                while True:
                    packet=None
                    if rank==0 and future.done():
                        try:packet=(True,future.result())
                        except BaseException as e:packet=(False,f'{type(e).__name__}: {e}')
                    rows=[packet];dist.broadcast_object_list(rows,src=0);payload=rows[0]
                    if payload is not None:break
                    time.sleep(.2)
        if not payload[0]: raise RuntimeError(payload[1])
        return payload[1]


    def all_call(action,world):
        """Coordinate rank-local loader/I/O errors before the next model collective."""
        result=None;error=None
        try: result=action()
        except Exception as e: error=f'{type(e).__name__}: {e}'
        errors=gather(error,world)
        if any(e is not None for e in errors): raise RuntimeError(str(errors))
        return result


    def setup(launch, *, training=True):
        r=launch['resources'];world=int(os.environ.get('WORLD_SIZE','1'))
        rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'))
        expected=r['gpus'] if training else 1
        if (world!=expected or not 0<=rank<world or local!=rank or not torch.cuda.is_available()
                or torch.cuda.device_count()!=expected):
            raise RuntimeError('Exactly the requested visible same-node GPUs are required')
        torch.cuda.set_device(local);device=torch.device('cuda',local)
        if world>1: dist.init_process_group('nccl',timeout=timedelta(minutes=5))
        if len(set(gather(socket.gethostname(),world)))!=1: raise ValueError('Same-node GPUs required')
        torch.set_num_threads(r['threads'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        for name in ('SIGTERM','SIGUSR1'): signal.signal(getattr(signal,name),stop_signal)
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True)
        drivers=set(driver.strip().splitlines())
        if len(drivers)!=1:raise ValueError('Cannot establish one NVIDIA driver identity')
        gpu=dict(name=torch.cuda.get_device_name(device),total_memory=torch.cuda.get_device_properties(device).total_memory,
                 capability=list(torch.cuda.get_device_capability(device)),driver=next(iter(drivers)))
        gpus=gather(gpu,world)
        if len({(g['name'],g['total_memory']) for g in gpus})!=1: raise ValueError('Mismatched GPUs')
        gpu['cuda_rng_state_bytes']=torch.cuda.get_rng_state(device).numel()
        if (launch['platform']!='sporc' or 'A100' not in gpu['name'] or gpu['capability']!=[8,0]
                or any(g!=gpu for g in gather(gpu,world))):
            raise ValueError('Wrong GPU type/memory')
        return rank,world,device,gpu


    def fresh(arm,device,world,*,trim=True,checkpointed=True,training_world=None):
        if world not in (1,2) or training_world not in (None,2):raise ValueError('Fixed two-rank training contract')
        seed_everything(101)
        base=(build_native(trim=trim) if arm=='control'
              else build_model(arm,trim=trim,checkpointed=checkpointed)).to(device)
        if (world if training_world is None else training_world)==2:
            base=torch.nn.SyncBatchNorm.convert_sync_batchnorm(base)
        if world==2:
            model=torch.nn.parallel.DistributedDataParallel(base,device_ids=[device.index],
                output_device=device.index,find_unused_parameters=False,gradient_as_bucket_view=True)
        else: model=base
        opt=build_optimizer(base,recipe())
        scaler=torch.amp.GradScaler(device.type,enabled=device.type=='cuda')
        return base,model,opt,scaler


    def finite_state(value):
        if isinstance(value,torch.Tensor): return bool(torch.isfinite(value).all())
        if isinstance(value,dict): return all(finite_state(v) for v in value.values())
        if isinstance(value,(tuple,list)): return all(finite_state(v) for v in value)
        if isinstance(value,float): return math.isfinite(value)
        return True

    def state_digest(value):
        """Deterministic replica evidence over all model buffers and Ranger state."""
        checksum=hashlib.sha256()
        def visit(x):
            if isinstance(x,torch.Tensor):
                y=x.detach().cpu().contiguous()
                checksum.update(str((y.dtype,tuple(y.shape))).encode());checksum.update(y.numpy().tobytes())
            elif isinstance(x,dict):
                for key in sorted(x,key=repr):checksum.update(repr(key).encode());visit(x[key])
            elif isinstance(x,(tuple,list)):
                checksum.update(type(x).__name__.encode())
                for child in x:visit(child)
            else:checksum.update(repr(x).encode())
        visit(value)
        return checksum.hexdigest()


    def input_health(values,device,world):
        ok=False
        try:
            # Weaver stacks every input group as float32, including the 0/1 mask.
            # Native SequenceTrimmer converts it to bool. Validate the native input
            # contract without rewriting preprocessing or accepting arbitrary truthy
            # values (NaN, fractional/negative values, etc.).
            raw_mask=values[3];mask=raw_mask.bool()
            numeric=raw_mask.dtype in (torch.bool,torch.uint8,torch.int8,torch.int16,
                torch.int32,torch.int64,torch.float16,torch.bfloat16,torch.float32,torch.float64)
            shape=(len(values)==4 and numeric and mask.ndim==3 and mask.shape[1]==1
                and mask.shape[0]>0 and 0<mask.shape[2]<=128)
            if shape:
                healthy=(torch.isfinite(raw_mask).all() & ((raw_mask==0)|(raw_mask==1)).all()
                    & mask.any(-1).all())
                for v,c in zip(values[:3],(2,17,4)):
                    shape=shape and v.shape==(mask.shape[0],c,mask.shape[2])
                    # Native BN/pair packing also see padding; require finite wrap inputs.
                    healthy=healthy & torch.isfinite(v).all()
                ok=shape and bool(healthy)
        except (RuntimeError,IndexError,TypeError,AttributeError):ok=False
        if not agree(ok,device,world): raise ValueError('Malformed/nonfinite/empty input on at least one rank')


    def optimizer_step(opt,scaler,parameters,device,world):
        """One rank's overflow skips BOTH replicas before either Ranger can step."""
        grads=[p.grad for p in parameters if p.grad is not None]
        if not grads:raise ValueError('No gradients')
        local=torch.stack([torch.isfinite(g).all() for g in grads]).all()
        healthy=agree(bool(local),device,world)
        old=scaler.get_scale()
        if scaler.is_enabled():
            if not hasattr(scaler,'_found_inf_per_device'):
                raise RuntimeError('Frozen GradScaler cannot coordinate overflow evidence')
            found=scaler._found_inf_per_device(opt)
            if not found:raise ValueError('GradScaler was not unscaled before coordinated step')
            for value in found.values():value.fill_(0. if healthy else 1.)
        elif not healthy:raise FloatingPointError('Nonfinite unscaled gradient')
        with scope('optimizer'):scaler.step(opt);scaler.update()
        skipped=int(scaler.get_scale()<old)
        if skipped!=int(not healthy):raise ValueError('Coordinated AMP skip disagrees with overflow')
        states=gather((skipped,scaler.get_scale(),opt.step_counter),world)
        if len(set(states))!=1:raise ValueError('Scaler/Lookahead ranks diverged')
        return skipped

    def step(base,model,opt,scaler,values,truth,index,world,*,audit=False,amp=True):
        device=truth.device;input_health(values,device,world)
        if not agree(truth.dtype==torch.long and truth.ndim==1 and len(truth)==len(values[0])
                     and bool(((truth>=0)&(truth<10)).all()),device,world):
            raise ValueError('Malformed labels')
        base.train();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups: group['lr']=learning_rate(index,recipe())
        expected=torch.float16 if amp and device.type=='cuda' else torch.float32
        with collect((index+1)%1000==0) as mechanism,model_precision(base,device,training=amp), (
                audit_precision(base,expected_dtype=expected) if audit else nullcontext()) as precision:
            with scope('native'):
                logits=model(*values);loss=torch.nn.functional.cross_entropy(logits,truth)
        if not agree(bool(torch.isfinite(loss)),device,world): raise FloatingPointError('Nonfinite loss/health')
        with scope('backward'):scaler.scale(loss).backward();scaler.unscale_(opt)
        if mechanism:
            mechanism['new_parameter_gradient_norms']={n:float(p.grad.detach().double().norm())
                for n,p in base.named_parameters() if ctx.model.head_key(n) and p.grad is not None
                and bool(torch.isfinite(p.grad).all())}
        skipped=optimizer_step(opt,scaler,list(base.parameters()),device,world)
        if not agree(bool(torch.stack([torch.isfinite(p).all() for p in base.parameters()]).all()),device,world):
            raise FloatingPointError('Nonfinite master parameter after optimizer/skip')
        return dict(loss=float(loss.detach()),skipped=skipped,precision=precision,
            scale=scaler.get_scale(),lookahead=opt.step_counter,learning_rate=opt.param_groups[0]['lr'],
            mechanism=mechanism)


    def synchronize(device,world=1):
        if device.type=='cuda': torch.cuda.synchronize(device)
        if world>1: dist.barrier()


    def replay(iterator,count,device,rank,world,*,root_only=False):
        for start in range(0,count,100):
            if stopping(device,world): raise SystemExit(75)
            n=min(100,count-start)
            def advance():
                for _ in range(n): next(iterator)
            if root_only: root_call(advance,rank,world)
            else: all_call(advance,world)
            if rank==0 and (start+n)%10000==0: log('replay',batches=start+n,total=count,root_only=root_only)

    locals_map=locals()
    r.__dict__.update({n:locals_map[n] for n in ["stop_signal","stopped","stopping","log","root_call","all_call","setup","fresh","finite_state","state_digest","input_health","optimizer_step","step","synchronize","replay"]})
    r.__dict__.update(tensors=tensors,fixed_batch=fixed_batch,split_batch=split_batch,parameter_digest=parameter_digest,
        seed_everything=seed_everything,gather=gather,agree=agree,build_model=build_model)
    return r

