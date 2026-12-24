"""Full-size unprofiled steps, independent profile witnesses, and honest peaks."""
import gc
from pathlib import Path
import time
import torch
from part_ev_fullscale.checkpoint import capture_rank_state
from . import policy as K,protocol as P

def peaks(device):
    if device.type!='cuda':return dict(allocated=0,reserved=0,allocation_retries=0,ooms=0)
    stats=torch.cuda.memory_stats(device)
    return dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device),
        allocation_retries=stats.get('num_alloc_retries',0),ooms=stats.get('num_ooms',0))

def fixed(c,n,rank,world):
    # Full declared global batch; the 64-token case models a representative
    # post-trim shape, not a new constituent cut for production.
    raw=c.source('fixtures').batch(512,n,seed=128512101,counts=[n]*512)
    return c.runtime.split_batch(raw,rank,world)

def cleanup(c,objects,device):
    objects[2].zero_grad(set_to_none=True);c.model.close(objects[0]);gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()

def timed(c,n,device,rank,world,*,small=False):
    from part_ev_transformer_sporc.diagnostics import HostSampler
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    R=c.runtime;objects=R.fresh('candidate',device,world,trim=False);raw=fixed(c,n,rank,world)
    warm,steps,windows=(1,2,[1,1]) if small else (K.POLICY['warmup'],K.POLICY['steps'],K.POLICY['windows'])
    R.seed_everything(101+rank);rows=[];history=[];sampler=HostSampler().start()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    try:
        for i in range(warm):
            if R.stopping(device,world):raise TimeoutError('Incomplete diagnostic warmup')
            xs,y=R.tensors(raw,device);R.step(*objects,xs,y,i,world)
        R.synchronize(device,world);ordinal=warm
        for count in windows:
            start=time.monotonic();cpu=time.process_time()
            for _ in range(count):
                if R.stopping(device,world):raise TimeoutError('Incomplete diagnostic timing')
                xs,y=R.tensors(raw,device);row=R.step(*objects,xs,y,ordinal,world);ordinal+=1
                if row['exposure_counts']!={'jets':512}:raise ValueError('Full global batch required')
                history.append({k:row[k] for k in ('attempt','loss','skipped','scale','growth_tracker','lookahead','learning_rate')})
            R.synchronize(device,world)
            rows.append(dict(steps=count,seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu))
        peak=peaks(device);host=sampler.stop()
        return dict(rank=rank,mode=c.mode,health=c.checks,particles=n,global_batch=512,local_batch=512//world,
            world_size=world,warmup=warm,steps=steps,windows=rows,seconds=sum(w['seconds'] for w in rows),
            history=history,skips=sum(r['skipped'] for r in history),peaks=peak,host=host,
            profiled=False,actual_ROOT_loading=False,includes_transfer=True,includes_Ranger=True)
    finally:sampler.stop();cleanup(c,objects,device)

def witness(c,n,device,rank,world,*,trace_path=None,output=None,small=False):
    """A separate execution: copying witness tensors never pollutes step timing."""
    from contextlib import nullcontext
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    R=c.runtime;objects=R.fresh('candidate',device,world,trim=False);raw=fixed(c,n,rank,world)
    warm=1 if small else K.POLICY['warmup'];R.seed_everything(101+rank)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    try:
        for i in range(warm):
            xs,y=R.tensors(raw,device);R.step(*objects,xs,y,i,world)
        R.synchronize(device,world)
        if trace_path is not None:
            trace_path=Path(trace_path)
            if output is None or not trace_path.resolve().is_relative_to((Path(output)/'results/traces').resolve()):
                raise ValueError('Owned diagnostic trace output required')
            if trace_path.exists():raise FileExistsError('Profile trace already exists')
            trace_path.parent.mkdir(parents=True,exist_ok=True)
            activities=[torch.profiler.ProfilerActivity.CPU]
            if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
            # Shapes are fixed and stored explicitly. Avoid shape-recording's
            # extra retained tensor references in a full-capacity timeline.
            profiler=torch.profiler.profile(activities=activities,record_shapes=False,profile_memory=True,with_stack=False)
        else:profiler=nullcontext()
        with profiler as prof:
            xs,y=R.tensors(raw,device);row=R.step(*objects,xs,y,warm,world);R.synchronize(device,world)
        result=dict(rank=rank,mode=c.mode,health=c.checks,particles=n,input_shapes=[list(x.shape) for x in xs],
            loss=torch.tensor(row['loss'],dtype=torch.float32),
            gradients={name:p.grad.detach().cpu().clone() for name,p in objects[0].named_parameters() if p.grad is not None},
            buffers={name:b.detach().cpu().clone() for name,b in objects[0].named_buffers()},
            rng=capture_rank_state(objects[0]),clocks={k:row[k] for k in ('attempt','skipped','scale','growth_tracker','lookahead','learning_rate')},
            peaks=peaks(device))
        if trace_path is not None:
            with P.raw_reservation(output,128*2**20):
                prof.export_chrome_trace(str(trace_path))
                if trace_path.stat().st_size>128*2**20:raise ValueError('Single-step profile trace exceeds 128 MiB')
            averages=[]
            def device_time(event,current,legacy):
                for key in (current,legacy):
                    if hasattr(event,key):return float(getattr(event,key))
                return None
            for event in prof.key_averages():
                averages.append(dict(name=event.key,calls=event.count,
                    self_cpu_us=float(event.self_cpu_time_total),inclusive_cpu_us=float(event.cpu_time_total),
                    self_device_us=device_time(event,'self_device_time_total','self_cuda_time_total'),
                    inclusive_device_us=device_time(event,'device_time_total','cuda_time_total')))
            result['profile']=dict(top_self_cpu=sorted(averages,key=lambda r:r['self_cpu_us'],reverse=True)[:30],
                top_self_device=sorted(averages,key=lambda r:r['self_device_us'] if r['self_device_us'] is not None else -1.,reverse=True)[:30],
                unsupported_fields=sorted({key for row in averages for key in ('self_device_us','inclusive_device_us') if row[key] is None}),
                synchronization=[r for r in averages if any(k in r['name'].lower() for k in
                    ('synchronize','local_scalar','allgather','all_gather','allreduce','all_reduce','nccl','syncbatchnorm'))],
                scopes=[r for r in averages if r['name'].startswith('axial.') or r['name'] in ('backward','optimizer')],
                note='Self and inclusive times are separate; overlapping scopes are never summed into percentages.')
            result['trace']=dict(file=str(trace_path),bytes=trace_path.stat().st_size,sha256=P.sha(trace_path))
        return result
    finally:cleanup(c,objects,device)

def compare_witness(actual,reference,c):
    Q=c.source('packets');S=c.source('restart')
    Q.close(actual['loss'],reference['loss'],rtol=.002,atol=.002)
    rows=Q.compare_gradients(actual['gradients'],reference['gradients'],amp=True)
    # These witnesses include repeated optimizer steps. Use the original
    # bounded trajectory policy for floating BN state, exact discrete state.
    S.compare(actual['buffers'],reference['buffers'])
    S.compare(actual['buffers']['input_mixing'],reference['buffers']['input_mixing'],exact=True)
    for key in ('rng','clocks'):S.compare(actual[key],reference[key],exact=True)
    return dict(passed=True,gradient_units=len(rows),maximum_ratio=max(r['maximum_tolerance_ratio'] for r in rows.values()))
