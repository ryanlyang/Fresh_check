"""Bounded no-retention mechanism diagnostics and actual-rank tiny profiles."""
import torch
import os
import re
from pathlib import Path
from contextlib import nullcontext
from . import runtime as R,scopes,observations as O
from .restart import cpu_copy,compare
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision

def memory(*,proc_root=Path('/proc'),cgroup_root=Path('/sys/fs/cgroup')):
    """Rank/loader family RSS and, when visible, the actual Slurm-job cgroup peak.

    Never mislabel the entire node's /sys/fs/cgroup/memory.peak as this job's peak.
    Summed process high-water marks are explicitly NOT simultaneous job RSS.
    """
    result={};pid=os.getpid();todo=[pid];seen=set();rss=hwm=0
    while todo:
        current=todo.pop()
        if current in seen:continue
        seen.add(current)
        try:
            status={}
            for line in (proc_root/str(current)/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:')):
                    name,value,*_=line.split();status[name.rstrip(':')+'_bytes']=int(value)*1024
            if current==pid:result.update(status)
            rss+=status.get('VmRSS_bytes',0);hwm+=status.get('VmHWM_bytes',0)
            todo.extend(int(x) for x in (proc_root/str(current)/'task'/str(current)/'children').read_text().split())
        except (OSError,ValueError):continue  # A worker may have just exited.
    result.update(process_family_current_rss_bytes=rss,process_family_sum_hwm_bytes=hwm,
        process_family_pids=sorted(seen),whole_job_peak_available=False)
    try:
        for line in (proc_root/str(pid)/'cgroup').read_text().splitlines():
            _,controllers,relative=line.split(':',2)
            if controllers and 'memory' not in controllers.split(','):continue
            parts=Path(relative).parts[1:]
            job=next((i for i,p in enumerate(parts) if re.fullmatch(r'job[_-]\d+(?:\.scope)?',p)),None)
            if job is None:continue
            base=cgroup_root if not controllers else cgroup_root/'memory'
            metric='memory.peak' if not controllers else 'memory.max_usage_in_bytes'
            path=base.joinpath(*parts[:job+1])/metric
            value=path.read_text().strip()
            if value.isdecimal():
                result.update(whole_job_peak_available=True,whole_job_cgroup_peak_bytes=int(value),
                    whole_job_cgroup_peak_path=str(path))
                break
    except (OSError,ValueError):pass
    return result

def expected_scopes(arm):
    return {'routing.native','routing.backward','routing.optimizer'}|(
        {'routing.delta',*{f'routing.source_{i}' for i in range(1,4)},
         *{f'routing.consumer_{i}' for i in range(3,9)}} if arm=='routing' else set())

def profile(arm,device,rank=0,world=1):
    from .verification import activate
    base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
    R.seed_everything(773);activate(base)
    values,y=R.tensors(R.fixed_batch(2,17),device)
    rows=[]
    for training in (True,False):
        base.train(training);base.zero_grad(set_to_none=True)
        activities=[torch.profiler.ProfilerActivity.CPU]
        if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
        token=scopes.ENABLED.set(True)
        try:
            with torch.profiler.profile(activities=activities,record_shapes=False,profile_memory=False,
                    with_stack=False,with_flops=True) as measured:
                if training:R.step(base,model,opt,scaler,values,y,0,world,amp=device.type=='cuda')
                else:
                    # Local eval, no DDP/SyncBN collectives. Both ranks profile their own model.
                    with torch.no_grad(),model_precision(base,device,training=False),(
                            scopes.scope('native') if arm=='control' else nullcontext()):base(*values)
                R.synchronize(device,world)
        finally:scopes.ENABLED.reset(token)
        entries={e.key:dict(calls=e.count,cpu_us=e.cpu_time_total,
            device_us=getattr(e,'device_time_total',0.)) for e in measured.key_averages()
            if e.key.startswith('routing.')}
        required=expected_scopes(arm)-({'routing.backward','routing.optimizer'} if not training else set())
        if set(entries)!=required or any(v['calls']<=0 or v['cpu_us']+v['device_us']<=0 for v in entries.values()):
            raise ValueError('Missing actual-rank profile stages')
        rows.append(dict(training=training,events=2,particles=17,stages=entries,
            profiler_visible_flops=sum(e.flops or 0 for e in measured.key_averages()),
            flops_convention='2 FLOPs/MAC; visible operators only, not complete model/training totals'))
    return rows

def sample(base,device):
    if not hasattr(base.mod,'depth_routing'):return dict(events=8,particles=17,routing=False)
    saved=cpu_copy(base.state_dict());rng=capture_rank_state(base)
    flags=[(m,m.training) for m in base.modules()];trim=base.mod.trimmer.enabled
    try:
        base.eval();base.mod.trimmer.enabled=False
        values,_=R.tensors(R.fixed_batch(8,17),device)
        with torch.no_grad(),model_precision(base,device,training=False),O.collect() as summary:
            expected=base(*values)
        effects={}
        with torch.no_grad(),model_precision(base,device,training=False):
            for mode in ('null','static','zero_first_value','drop_first','swap_identities'):
                with O.intervene(mode):changed=base(*values)
                effects[mode]=float((changed-expected).abs().max())
        return dict(events=8,particles=17,routing=True,summary=summary,interventions=effects,
            note='Sensitivity only; not independently trained ablations. No adaptive penalties or resets.')
    finally:
        compare(base.state_dict(),saved,exact=True)
        for m,flag in flags:m.training=flag
        base.mod.trimmer.enabled=trim;restore_rank_state(base,rng)
