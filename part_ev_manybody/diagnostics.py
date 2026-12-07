"""Linux host accounting and tiny active forward/backward scope summaries."""
import os
from pathlib import Path
import torch
from . import runtime as R

REQUIRED_SCOPES={'native_model_forward','manybody.native_state_features','manybody.role_projection',
    'manybody.weight_normalization','manybody.moments','manybody.distinct_correction',
    'manybody.order_normalization','manybody.readouts','backward','optimizer'}

def memory():
    records=[];pending=[os.getpid()];seen=set()
    while pending:
        pid=pending.pop()
        if pid in seen:continue
        seen.add(pid);root=Path('/proc')/str(pid)
        try:
            row={'pid':pid}
            for line in (root/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:')):
                    name,value,*_=line.split();row[name.rstrip(':')]=int(value)*1024
            records.append(row)
            pending.extend(int(x) for x in (root/'task'/str(pid)/'children').read_text().split())
        except (FileNotFoundError,PermissionError):pass
    result=dict(processes=records,process_tree_rss=sum(r.get('VmRSS',0) for r in records),
        process_tree_hwm_sum=sum(r.get('VmHWM',0) for r in records))
    group=Path('/proc/self/cgroup')
    if group.exists():
        for line in group.read_text().splitlines():
            if line.startswith('0::'):
                directory=Path('/sys/fs/cgroup')/line.split('::',1)[1].lstrip('/')
                result['cgroup_path']=str(directory)
                for name in ('memory.peak','memory.current','memory.max'):
                    p=directory/name
                    if p.exists():
                        value=p.read_text().strip();result[name]=int(value) if value.isdecimal() else value
                p=directory/'memory.events'
                if p.exists():result['memory.events']={k:int(v) for k,v in (s.split() for s in p.read_text().splitlines())}
    return result

def profile(device):
    from .verification import activate
    model,opt,scaler=R.fresh('manybody',device,trim=False);activate(model)
    values,y=R.tensors(R.fixed_batch(2,17),device)
    activities=[torch.profiler.ProfilerActivity.CPU]
    if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities,record_shapes=True,with_flops=True) as prof:
        R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda');R.synchronize(device)
    stages={};visible=0;excluded=[]
    for row in prof.key_averages():
        visible+=row.flops or 0
        if row.key in REQUIRED_SCOPES:
            stages[row.key]=dict(calls=row.count,cpu_us=row.cpu_time_total,
                device_us=getattr(row,'device_time_total',getattr(row,'cuda_time_total',0.)))
        if row.key.startswith(('aten::tanh','aten::div','aten::rsqrt','aten::layer_norm','aten::gelu')) and not row.flops:
            excluded.append(row.key)
    if set(stages)!=REQUIRED_SCOPES:raise ValueError('Missing active many-body profile scopes')
    return dict(passed=True,events=2,particles=17,stages=stages,visible_forward_backward_flops=visible,
        checkpoint_recomputation_included=True,excluded_operations=sorted(set(excluded)),
        analytical_full128_added_forward_subtotal=364904448,
        note='Partial profiler FLOPs; analytic subtotal excludes native model/nonlinearities/backward; not total-model FLOPs.')
