"""Disposable tiny profile and detached mechanism sensitivity summaries."""
import io
import os
import re
from pathlib import Path
import torch
from . import runtime as R
from .scopes import ENABLED,scope
from .observations import collect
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

def expected_scopes(arm,training):
    required={'backward','optimizer'} if training else set()
    required|={'export','native'}
    if arm=='decay':required|={'slot_projections',*{'slot_round_'+str(i) for i in range(3)},'gru',
        'locality','physical_views','slot_encoder','pair_encoder','nested_encoder','twopair_encoder',
        'composite_geometry','pool_statistics','fusion'}
    return {'decay.'+n for n in required}

def profile(arm,device):
    from .verification import activate
    base,model,opt,scaler=R.fresh(arm,device,1,trim=False);activate(base)
    values,y=R.tensors(R.fixed_batch(2,17),device);records=[]
    for training in (True,False):
        activities=[torch.profiler.ProfilerActivity.CPU]
        if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
        token=ENABLED.set(True)
        try:
            with torch.profiler.profile(activities=activities,with_flops=True) as profiler:
                if training:R.step(base,model,opt,scaler,values,y,0,1,amp=device.type=='cuda')
                else:
                    base.eval()
                    with torch.no_grad(),model_precision(base,device,training=False),scope('native'):
                        base(*values)
                with scope('export'):
                    buffer=io.BytesIO();torch.save(cpu_copy(base.state_dict()),buffer)
                R.synchronize(device)
        finally:ENABLED.reset(token)
        entries={}
        for e in profiler.key_averages():
            if e.key.startswith('decay.'):
                entries[e.key]=dict(calls=e.count,cpu_us=e.cpu_time_total,device_us=getattr(e,'device_time_total',0.))
        if not expected_scopes(arm,training)<=entries.keys():raise ValueError('Missing bounded profile scopes')
        records.append(dict(training=training,events=2,particles=17,stages=entries,
            profiler_visible_flops=sum(e.flops or 0 for e in profiler.key_averages()),
            flops_convention='2 FLOPs/MAC; visible operators only, not whole model/corpus FLOPs'))
    return records

def sample(base,device):
    values,_=R.tensors(R.fixed_batch(8,17),device)
    rng=capture_rank_state(base);flags=[(m,m.training) for m in base.modules()]
    saved=cpu_copy(base.state_dict());trim=base.mod.trimmer.enabled
    try:
        base.eval();base.mod.trimmer.enabled=False
        with torch.no_grad(),model_precision(base,device,training=False),collect() as observations:
            if getattr(base,'study_architecture',None)=='decay':
                out,details=base.mod.forward_details(values[1],values[2],values[3])
                h,z,p,valid,delta,views,g,probability,healthy=details;head=base.mod.decay_hypotheses
                effects={}
                for index,label in enumerate(('pair','nested','twopair')):
                    changed_g=g.clone();changed_p=probability.clone()
                    changed_g[:,index]=0;changed_p[:,index]=0
                    modified,_=head.fuse(views,z,changed_g,changed_p)
                    effects['null_'+label]=float((modified-delta).abs().max())
                zero_g=torch.zeros_like(g);zero_p=torch.zeros_like(probability)
                modified,_=head.fuse(views,z,zero_g,zero_p)
                effects['null_all_combinations']=float((modified-delta).abs().max())
            else:
                out=base(*values);healthy=out.isfinite().all();effects={}
        return dict(events=8,particles=17,finite=bool(healthy),candidate=bool(observations),
            summary=observations,interventions=effects,
            note='Fixed-fixture sensitivities, not independently trained grouping controls or truth-prong probabilities.')
    finally:
        base.mod.trimmer.enabled=trim
        for m,flag in flags:m.training=flag
        restore_rank_state(base,rng);compare(base.state_dict(),saved,exact=True)

