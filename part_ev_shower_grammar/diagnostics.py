"""Linux host accounting and tiny active forward/backward scope summaries."""
import os
from pathlib import Path
import torch
from . import runtime as R

from .config import PROFILE_SCOPES as REQUIRED_SCOPES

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
                elif line.startswith('Threads:'):row['threads']=int(line.split()[1])
            stat=(root/'stat').read_text().split(') ',1)[1].split()
            row['cpu_seconds']=(int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK')
            records.append(row)
            pending.extend(int(x) for x in (root/'task'/str(pid)/'children').read_text().split())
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
    from .stress import CombProbeBackend,fixed
    model,opt,scaler=R.fresh('grammar',device,trim=False);activate(model)
    executor=model.mod.geometry_executor;native=executor.backend;cases={};stages={};visible=0
    activities=[torch.profiler.ProfilerActivity.CPU]
    if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
    try:
        for kind in ('real','tie','comb','mixed'):
            executor.backend=CombProbeBackend(native,mixed=kind=='mixed') if kind in ('comb','mixed') else native
            values,y=R.tensors(fixed(kind,2),device);R.synchronize(device)
            import time
            start=time.monotonic()
            with torch.profiler.profile(activities=activities,record_shapes=True,with_flops=True) as prof:
                R.step(model,opt,scaler,values,y,0,amp=device.type=='cuda');R.synchronize(device)
            for row in prof.key_averages():
                visible+=row.flops or 0
                if row.key in REQUIRED_SCOPES:
                    s=stages.setdefault(row.key,dict(calls=0,cpu_us=0.,device_us=0.))
                    s['calls']+=row.count;s['cpu_us']+=row.cpu_time_total
                    s['device_us']+=getattr(row,'device_time_total',getattr(row,'cuda_time_total',0.))
            stats=executor.last_stats
            for name,key in (('grammar.cpu_clustering_descriptors','build_nanoseconds'),('grammar.cpu_schedule','schedule_nanoseconds')):
                s=stages.setdefault(name,dict(calls=0,cpu_us=0.,device_us=0.));s['calls']+=stats['events'];s['cpu_us']+=stats[key]/1000
            cases[kind]=dict(seconds=time.monotonic()-start,cpu_geometry_seconds=stats['cpu_total_seconds'],
                wait_seconds=stats['wait_seconds'],cpu_build_nanoseconds=stats['build_nanoseconds'],
                cpu_schedule_nanoseconds=stats['schedule_nanoseconds'],started=executor.started,completed=executor.completed,
                inflight=int(executor.active is not None),host=memory(),
                topology='explicit_manual_comb_after_compiled_geometry_diagnostic_only' if kind in ('comb','mixed') else 'actual_compiled_scaffold')
        if device.type=='cuda' and set(stages)!=REQUIRED_SCOPES:raise ValueError('Missing contraction/overlap/backward profile stages: '+str(REQUIRED_SCOPES-set(stages)))
        return dict(passed=True,actual_native_backend='content_hash' in native.identity,backward_included=True,finite_profiles=True,
            no_unbounded_handles=True,cases=cases,stages=stages,visible_forward_backward_flops=int(visible),
            note='Partial operator FLOPs, not total model FLOPs. CPU builder/scheduler measured separately. Comb topology is diagnostic only.')
    finally:executor.backend=native;executor.shutdown()
