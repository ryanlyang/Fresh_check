"""Bounded phase traces without clearing any high-water counter mid-arm.

Snapshots report cumulative allocator peaks, NOT independent phase maxima.
The first phase whose high water grows identifies the interval of that growth.
Unused cache is released at boundaries, never on each ordinary training step.
"""
from copy import deepcopy
import gc
import time
from .memory_policy import POLICY


def snapshot(device):
    import torch
    keys=('allocated','reserved','peak_allocated','peak_reserved','inactive_split','allocation_retries','ooms')
    if device.type!='cuda':return dict(device_type=device.type,**dict.fromkeys(keys,0))
    torch.cuda.synchronize(device)
    s=torch.cuda.memory_stats(device)
    # Read one coherent allocator-stat snapshot. Separate getter calls can
    # straddle a root_call heartbeat allocation on the main NCCL thread.
    return dict(device_type='cuda',allocated=int(s['allocated_bytes.all.current']),
        reserved=int(s['reserved_bytes.all.current']),peak_allocated=int(s['allocated_bytes.all.peak']),
        peak_reserved=int(s['reserved_bytes.all.peak']),inactive_split=int(s.get('inactive_split_bytes.all.current',0)),
        allocation_retries=int(s.get('num_alloc_retries',0)),ooms=int(s.get('num_ooms',0)))


def boundary(base,device,*,cleanup=True):
    import torch
    start=time.monotonic();before=snapshot(device)
    if cleanup:
        # Only completed gradients are discarded. No weights, optimizer/scaler
        # clocks, buffers, modes, RNG or stream cursors are reset here.
        base.zero_grad(set_to_none=True)
        gc.collect()
        if device.type=='cuda':
            with torch.cuda.device(device):torch.cuda.empty_cache()
    after=snapshot(device)
    return dict(before=before,after=after,seconds=time.monotonic()-start,
        gradients_cleared=cleanup and all(p.grad is None for p in base.parameters()))


class Phase:
    def __init__(self,name,base,device,*,cleanup=True,coordinate=None,scope='all_ranks'):
        self.base=base;self.device=device;self.coordinate=coordinate or (lambda action:action())
        self.row=dict(name=name,scope=scope,cleanup=cleanup,passed=False)
    def __enter__(self):
        self.start=time.monotonic()
        self.row['enter']=self.coordinate(lambda:boundary(self.base,self.device,cleanup=self.row['cleanup']))
        return self.row
    def __exit__(self,kind,value,tb):
        self.row['finish']=self.coordinate(lambda:snapshot(self.device))
        self.row['leave']=self.coordinate(lambda:boundary(self.base,self.device,cleanup=self.row['cleanup']))
        self.row.update(seconds=time.monotonic()-self.start,passed=kind is None)
        return False


class Trace:
    def __init__(self,base,device,*,coordinate=None):
        self.base=base;self.device=device;self.coordinate=coordinate;self.rows=[]
        self.initial=snapshot(device)
    def phase(self,name,*,cleanup=True):
        phase=Phase(name,self.base,self.device,cleanup=cleanup,coordinate=self.coordinate)
        self.rows.append(phase.row)
        return phase
    def finish(self):
        return dict(policy=deepcopy(POLICY),initial=self.initial,phases=self.rows,final=snapshot(self.device))
