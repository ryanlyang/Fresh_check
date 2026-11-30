"""Disposable tiny profile and detached mechanism sensitivity summaries."""
import io
import os
from pathlib import Path
import torch
from . import runtime as R
from .scopes import ENABLED,scope
from .pooling import pool
from .restart import cpu_copy,compare
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision

def memory():
    """Process tree RSS/HWM, host availability and the process's own cgroup."""
    result={'processes':[]};pending=[os.getpid()];seen=set()
    while pending:
        pid=pending.pop()
        if pid in seen:continue
        seen.add(pid);directory=Path('/proc')/str(pid)
        try:
            entry={'pid':pid}
            for line in (directory/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:')):
                    key,value,*_=line.split();entry[key.rstrip(':')+'_bytes']=int(value)*1024
            result['processes'].append(entry)
            children=directory/'task'/str(pid)/'children'
            pending.extend(int(v) for v in children.read_text().split())
        except (FileNotFoundError,PermissionError):continue
    result['process_tree_rss_bytes']=sum(p.get('VmRSS_bytes',0) for p in result['processes'])
    result['process_tree_sum_individual_hwm_bytes']=sum(p.get('VmHWM_bytes',0) for p in result['processes'])
    meminfo=Path('/proc/meminfo')
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith(('MemAvailable:','MemTotal:')):
                key,value,*_=line.split();result[key.rstrip(':')+'_bytes']=int(value)*1024
    group=Path('/proc/self/cgroup')
    if group.exists():
        for line in group.read_text().splitlines():
            if line.startswith('0::'):
                path=Path('/sys/fs/cgroup')/line.split('::',1)[1].lstrip('/')
                result['cgroup_path']=str(path)
                for name in ('memory.peak','memory.current','memory.max'):
                    if (path/name).is_file():
                        value=(path/name).read_text().strip()
                        result['cgroup_'+name.replace('.','_')]=int(value) if value.isdecimal() else value
    result['note']='Process-tree sampling plus cgroup high water; individual HWM sums are not a simultaneous peak.'
    return result

def expected_scopes(arm,training):
    required={'backward','optimizer'} if training else set()
    required|={'export','native'}
    if arm=='hypothesis':required|={'decoder_0','decoder_1','pair_projection','contraction','merge','scorer'}
    return {'hypothesis.'+n for n in required}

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
                if training:R.step(base,model,opt,scaler,values,y,0,1,amp=False)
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
            if e.key.startswith('hypothesis.'):
                entries[e.key]=dict(calls=e.count,cpu_us=e.cpu_time_total,device_us=getattr(e,'device_time_total',0.))
        if not expected_scopes(arm,training)<=entries.keys():raise ValueError('Missing bounded profile scopes')
        records.append(dict(training=training,events=2,particles=17,stages=entries,
            profiler_visible_flops=sum(e.flops or 0 for e in profiler.key_averages()),
            flops_convention='2 FLOPs/MAC; visible operators only, not whole model/corpus FLOPs'))
    return records

def sample(base,device):
    values,_=R.tensors(R.fixed_batch(8,17),device)
    rng=capture_rank_state(base);flags=[(m,m.training) for m in base.modules()]
    state=cpu_copy(base.state_dict());trim=base.mod.trimmer.enabled
    try:
        base.eval();base.mod.trimmer.enabled=False
        with torch.no_grad(),model_precision(base,device,training=False):
            if not hasattr(base.mod,'class_hypothesis'):
                out=base(*values)
                return dict(events=8,particles=17,finite=bool(out.isfinite().all()),candidate=False)
            logits,details=base.mod.forward_details(values[1],values[2],values[3])
            z,h,source,u,a,b,g,mass,delta,healthy=details;head=base.mod.class_hypothesis
            effects={}
            effects['zero_pair_support']=float((head.score(z,u,torch.zeros_like(g),torch.zeros_like(mass))-delta).abs().max())
            edge=base.mod.blocks[-1].attn.attention.state.edge.weight
            for label,left,right in [('swapped_roles',b,a),('uniform_roles',
                source.valid[:,None,None].expand_as(a)/source.valid.sum(-1)[:,None,None,None],
                source.valid[:,None,None].expand_as(b)/source.valid.sum(-1)[:,None,None,None])]:
                pg,pm,_=pool(source,left,right,edge,head.pair_value.weight,checkpointed=False)
                effects[label]=float((head.score(z,u,pg,pm)-delta).abs().max())
            entropy=lambda x:(-(x*x.clamp_min(1e-30).log()).sum(-1).mean(0)).cpu().tolist()
            return dict(events=8,particles=17,candidate=True,finite=bool(healthy),
                correction_rms=float(delta.square().mean().sqrt()),correction_max=float(delta.abs().max()),
                class_rms=delta.square().mean(0).sqrt().cpu().tolist(),
                role_entropy=[entropy(a),entropy(b)],mass_mean=mass.mean(0).cpu().tolist(),
                mass_below_zeta=float((mass<.001).float().mean()),interventions=effects)
    finally:
        base.mod.trimmer.enabled=trim
        for m,flag in flags:m.training=flag
        restore_rank_state(base,rng);compare(base.state_dict(),state,exact=True)
