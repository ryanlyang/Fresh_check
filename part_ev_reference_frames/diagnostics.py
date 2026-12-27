"""Linux host accounting and tiny active forward/backward scope summaries."""
import os
from pathlib import Path
import torch
from . import runtime as R

from .config import PROFILE_SCOPES as REQUIRED_SCOPES

def memory():
    owner=os.getpid();records=[];pending=[owner];seen=set()
    while pending:
        pid=pending.pop()
        if pid in seen:continue
        seen.add(pid);root=Path('/proc')/str(pid)
        try:
            row={'pid':pid}
            for line in (root/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:')):
                    name,value,*_=line.split();row[name.rstrip(':')]=int(value)*1024
                elif line.startswith('Threads:'):row['threads']=int(line.split()[1])
            stat=(root/'stat').read_text().split(') ',1)[1].split()
            row['cpu_seconds']=(int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK')
            records.append(row)
            pending.extend(int(x) for x in (root/'task'/str(pid)/'children').read_text().split())
        except ProcessLookupError:
            # /proc may return ESRCH after a discovered child exits. Keep any
            # completed reads, but never hide a failure to read our own PID.
            if pid==owner:raise
        except (FileNotFoundError,PermissionError):pass
    result=dict(processes=records,process_tree_rss=sum(r.get('VmRSS',0) for r in records),
        process_tree_hwm_sum=sum(r.get('VmHWM',0) for r in records),
        process_tree_threads=sum(r.get('threads',0) for r in records),
        process_tree_cpu_seconds=sum(r.get('cpu_seconds',0) for r in records))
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
    from .stress import fixed
    from .observations import collect,count_scope,counts_from
    from .model import assert_clear
    model,opt,scaler=R.fresh('frames',device,trim=False);activate(model);stages={};visible=0;cases={};excluded=set()
    activities=[torch.profiler.ProfilerActivity.CPU]
    if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
    import time
    for kind in ('real','highboost','transition','collinear_low','mixed'):
        xs,y=R.tensors(fixed(kind,5),device);R.synchronize(device);start=time.monotonic()
        # Forward and checkpoint recomputation/backward stay in this trace.
        with torch.profiler.profile(activities=activities,record_shapes=True,with_flops=True) as prof:
            step=R.step(model,opt,scaler,xs,y,0,audit=True,amp=device.type=='cuda')
            R.synchronize(device)
        assert_clear(model)
        for row in prof.key_averages():
            visible+=row.flops or 0
            if row.key in REQUIRED_SCOPES:
                s=stages.setdefault(row.key,dict(calls=0,cpu_us=0.,device_us=0.))
                s['calls']+=row.count;s['cpu_us']+=row.cpu_time_total;s['device_us']+=getattr(row,'device_time_total',getattr(row,'cuda_time_total',0.))
            if row.key.startswith('aten::') and not row.flops:excluded.add(row.key)
        cases[kind]=dict(seconds=time.monotonic()-start,host=memory(),caches_clear=True,health=step['diagnostics'])
    if set(stages)!=REQUIRED_SCOPES:raise ValueError('Missing observed frame profile stages: '+str(REQUIRED_SCOPES-set(stages)))
    return dict(passed=True,cases=cases,stages=stages,backward_and_recomputation=True,no_bound_views=True,
        visible_forward_backward_flops=int(visible),excluded_operations=sorted(excluded),
        analytic_full128_partial_forward_macs_per_jet=146817024,
        note='Partial operator FLOPs, not full-model FLOPs. Analytic subtotal excludes native/nonlinearities/backward/recomputation.')
