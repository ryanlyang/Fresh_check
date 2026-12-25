"""Full-size unprofiled steps, independent profile witnesses, and honest peaks."""
import gc
import time
import torch
from . import policy as K,protocol as P

class MemoryLimit(RuntimeError):
    def __init__(self,rows):super().__init__('Full-capacity memory exceeds fixed headroom gate');self.rows=rows

def memory_gate(c,device,world):
    rows=c.runtime.gather(peaks(device),world)
    if device.type=='cuda':
        total=torch.cuda.get_device_properties(device).total_memory
        if any(not 0<p['allocated']<=p['reserved']<K.POLICY['capacity_fraction']*total or p['ooms'] for p in rows):raise MemoryLimit(rows)
    return rows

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
    initial=R.parameter_digest(objects[0])
    warm,steps,windows=(1,2,[1,1]) if small else (K.POLICY['warmup'],K.POLICY['steps'],K.POLICY['windows'])
    R.seed_everything(101+rank);rows=[];history=[];sampler=HostSampler().start()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    try:
        for i in range(warm):
            if R.stopping(device,world):raise TimeoutError('Incomplete diagnostic warmup')
            xs,y=R.tensors(raw,device);R.step(*objects,xs,y,i,world)
        memory_gate(c,device,world)  # Outside every measured timing window.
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
        peak=peaks(device);memory_gate(c,device,world);host=sampler.stop()
        return dict(rank=rank,mode=c.mode,health=c.checks,particles=n,global_batch=512,local_batch=512//world,
            world_size=world,warmup=warm,steps=steps,windows=rows,seconds=sum(w['seconds'] for w in rows),
            history=history,skips=sum(r['skipped'] for r in history),peaks=peak,host=host,
            profiled=False,actual_ROOT_loading=False,includes_transfer=True,includes_Ranger=True,
            initial_parameter_sha256=initial,input_shapes=[list(x.shape) for x in xs])
    finally:sampler.stop();cleanup(c,objects,device)
