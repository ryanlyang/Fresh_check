"""Bounded Linux process-tree/cgroup memory and tiny active profiles."""
import os
import threading
import time
from pathlib import Path
import torch
from . import runtime as R

class HostSampler:
    """Continuous process-tree samples plus kernel HWM/cgroup peak records."""
    def __init__(self):
        self.event=threading.Event();self.samples=0;self.peak=0;self.thread=None;self.error=None
    def start(self):
        def collect():
            try:
                while not self.event.is_set():
                    row=memory();self.peak=max(self.peak,row['process_tree_rss']);self.samples+=1
                    self.event.wait(.02)
            except BaseException as error:self.error=error
        self.thread=threading.Thread(target=collect,daemon=True);self.thread.start();return self
    def stop(self):
        self.event.set()
        if self.thread is not None:self.thread.join(timeout=10)
        if self.thread is not None and self.thread.is_alive():raise RuntimeError('Host sampler did not stop')
        if self.error is not None:raise RuntimeError('Host sampler failed') from self.error
        return dict(memory(),sampled_process_tree_peak=self.peak,samples=self.samples)

def memory():
    owner=os.getpid();rows=[];pending=[owner];seen=set()
    while pending:
        pid=pending.pop()
        if pid in seen:continue
        seen.add(pid);root=Path('/proc')/str(pid)
        try:
            row={'pid':pid}
            for line in (root/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:')):
                    name,value,*_=line.split();row[name.rstrip(':')]=int(value)*1024
            rows.append(row)
            pending.extend(int(x) for x in (root/'task'/str(pid)/'children').read_text().split())
        except ProcessLookupError:
            # An exiting child may disappear after discovery or file opening.
            # Preserve completed reads; owner and cgroup failures stay fatal.
            if pid==owner:raise
        except (FileNotFoundError,PermissionError):pass
    result=dict(processes=rows,process_tree_rss=sum(r.get('VmRSS',0) for r in rows),
        process_tree_hwm_sum=sum(r.get('VmHWM',0) for r in rows))
    group=Path('/proc/self/cgroup')
    if group.exists():
        for line in group.read_text().splitlines():
            if line.startswith('0::'):
                directory=Path('/sys/fs/cgroup')/line.split('::',1)[1].lstrip('/')
                result['cgroup_path']=str(directory)
                for name in ('memory.peak','memory.current','memory.max'):
                    p=directory/name
                    if p.exists():
                        text=p.read_text().strip()
                        result[name]=int(text) if text.isdecimal() else text
                p=directory/'memory.events'
                if p.exists():result['memory.events']={k:int(v) for k,v in (s.split() for s in p.read_text().splitlines())}
    return result

def profile(device):
    model,opt,scaler=R.fresh('candidate',device,trim=False)
    values,y=R.tensors(R.fixed_batch(2,17),device)
    activities=[torch.profiler.ProfilerActivity.CPU]
    if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities,record_shapes=True,with_flops=True) as prof:
        R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda')
        R.synchronize(device)
    scopes={};visible_flops=0;unsupported=[]
    for row in prof.key_averages():
        visible_flops+=row.flops or 0
        if row.key in REQUIRED_SCOPES:
            scopes[row.key]=dict(calls=row.count,cpu_us=row.cpu_time_total,
                device_us=getattr(row,'device_time_total',getattr(row,'cuda_time_total',0.)))
        if row.key.startswith('aten::') and not row.flops:unsupported.append(row.key)
    if set(scopes)!=REQUIRED_SCOPES:raise ValueError('Missing mandatory profile scopes: '+str(REQUIRED_SCOPES-set(scopes)))
    return dict(passed=True,events=2,particles=17,stages=scopes,visible_forward_backward_flops=visible_flops,
                excluded_operations=sorted(set(unsupported)),
                full_capacity_particle_attention_elements=512*8*128*128,
                full_capacity_family_attention_elements=512*128*4*4*4,
                query_tile_bytes=512*8*32*128*4,
                note='Partial profiler FLOPs, not total-model FLOPs. Zero-reported operators include arithmetic, indexing and memory work.')

from .config import PROFILE_SCOPES as REQUIRED_SCOPES
