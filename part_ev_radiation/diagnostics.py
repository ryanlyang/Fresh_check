"""Bounded Linux process-tree/cgroup memory and tiny active profiles."""
import os
from pathlib import Path
import torch
from . import runtime as R

def memory():
    rows=[];pending=[os.getpid()];seen=set()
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
    from .verification import activate
    model,opt,scaler=R.fresh('radiation',device,trim=False);activate(model)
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
                full_probability_bank_bytes=512*6*2*2*128*8,
                pair_tile_probability_bytes=512*2*2*2*128*8,
                shared_fp64_view_bytes=512*128*32*8,
                forbidden_expanded_view_bytes=512*6*2*2*128*32*8,
                note='Partial profiler FLOPs, not total-model FLOPs. Zero-reported operators include arithmetic, indexing and memory work.')

REQUIRED_SCOPES={'native','radiation.views','radiation.geometry','radiation.seeds','radiation.refinement',
    'radiation.kernels','radiation.statistics','radiation.pair_encoder','radiation.fusion','backward','optimizer'}


