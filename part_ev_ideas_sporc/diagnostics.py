"""Bounded actual-DDP profiles; original method diagnostics run root-only in eval."""
import io
from types import SimpleNamespace
import torch
from part_ev_fullscale.checkpoint import capture_rank_state,restore_rank_state
from part_ev_screen.precision import model_precision
from part_ev_transport.diagnostics import memory


def create(ctx):
    R=ctx.runtime;source=ctx.source_diagnostics;scopes=ctx.scopes
    def expected_scopes(arm,training=True):
        return source.expected_scopes('control' if arm=='control' else ctx.config.source_arm,training)
    def profile(arm,device,rank,world):
        base,model,opt,scaler=R.fresh(arm,device,world,trim=False)
        ctx.local_verification.activate(base)
        values,y=R.tensors(R.split_batch(R.fixed_batch(2*world,17),rank,world),device)
        records=[]
        for training in (True,False):
            activities=[torch.profiler.ProfilerActivity.CPU]
            if device.type=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
            token=scopes.ENABLED.set(True)
            try:
                with torch.profiler.profile(activities=activities,with_flops=True) as profiler:
                    if training:R.step(base,model,opt,scaler,values,y,0,world,amp=False)
                    else:
                        base.eval()
                        with torch.no_grad(),model_precision(base,device,training=False),scopes.scope('native'):base(*values)
                    with scopes.scope('export'):
                        buffer=io.BytesIO();torch.save(ctx.restart.cpu_copy(base.state_dict()),buffer)
                    R.synchronize(device,world)
            finally:scopes.ENABLED.reset(token)
            entries={e.key:dict(calls=e.count,cpu_us=e.cpu_time_total,device_us=getattr(e,'device_time_total',0.))
                for e in profiler.key_averages() if e.key in expected_scopes(arm,training)}
            if set(entries)!=expected_scopes(arm,training):raise ValueError('Missing actual-DDP method profile scopes')
            records.append(dict(training=training,events=len(y),particles=17,stages=entries,
                profiler_visible_flops=sum(e.flops or 0 for e in profiler.key_averages()),
                flops_convention='2 FLOPs/MAC; visible operators only, not total training FLOPs'))
        return records
    return SimpleNamespace(memory=memory,expected_scopes=expected_scopes,profile=profile,sample=source.sample)
