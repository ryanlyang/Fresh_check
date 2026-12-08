"""Mature DDP coordination with study-local FP32 CE, health and frame counters."""
from contextlib import nullcontext
from contextvars import copy_context
import math
import os
from pathlib import Path
import time
import torch
from part_ev_fullscale.protocol import learning_rate
from part_ev_screen.precision import model_precision
from part_ev_ideas_sporc.runtime import create as distributed_runtime
from .population import count_scope,counts_from,empty_counts,add_counts


def create(ctx):
    r=distributed_runtime(ctx);root_call=r.root_call
    from part_ev_reference_frames.runtime import parameter_digest
    r.fixed_batch=ctx.source('runtime').fixed_batch
    r.parameter_digest=parameter_digest  # Includes every named buffer, not just parameters.
    def root(action,rank,world):
        context=copy_context()
        return root_call(lambda:context.run(action),rank,world)
    r.root_call=root
    def stopped():
        marker=os.environ.get('EVREADOUTS_STOP_FILE')
        return r.STOP or time.monotonic()>=r.DEADLINE or bool(marker and Path(marker).exists())
    def stopping(device,world):return not r.agree(not stopped(),device,world)
    r.stopped=stopped;r.stopping=stopping

    def step(base,model,opt,scaler,values,truth,index,world,*,audit=False,amp=True):
        device=truth.device;r.input_health(values,device,world)
        if not r.agree(truth.dtype==torch.long and truth.shape==(len(values[0]),)
            and bool(((truth>=0)&(truth<10)).all()),device,world):raise ValueError('Malformed rank labels')
        base.train();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=learning_rate(index,ctx.config.recipe())
        expected=torch.float16 if amp and device.type=='cuda' else torch.float32
        def forward():
            with count_scope(ctx) as physical,ctx.observations.collect(audit or (index+1)%1000==0) as diagnostics,model_precision(base,device,training=amp),(
                ctx.precision.audit_precision(base,expected_dtype=expected) if audit else nullcontext()) as precision:
                with torch.profiler.record_function('sporc.forward'):logits=model(*values)
                loss=torch.nn.functional.cross_entropy(logits.float(),truth)
            counts=counts_from(physical,len(truth),candidate=base.study_architecture!='control')
            return loss,precision,diagnostics,counts
        loss,precision,diagnostics,counts=r.all_call(forward,world)
        if not r.agree(bool(loss.isfinite()),device,world):raise FloatingPointError('Nonfinite rank forward; no backward or update')
        with torch.profiler.record_function('sporc.backward'):
            scaler.scale(loss).backward();scaler.unscale_(opt)
        grad=[p.grad for p in base.parameters() if p.grad is not None]
        norm=torch.stack([g.detach().float().norm() for g in grad]).norm()
        with torch.profiler.record_function('sporc.optimizer'):
            skipped=r.optimizer_step(opt,scaler,list(base.parameters()),device,world)
        if not r.agree(bool(torch.stack([p.isfinite().all() for p in base.parameters()]).all()),device,world):
            raise FloatingPointError('Nonfinite master parameter after coordinated update')
        total=empty_counts()
        for rank_counts in r.gather(counts,world):total=add_counts(total,rank_counts)
        gradient_norm=float(norm) if bool(norm.isfinite()) else None
        if gradient_norm is None and not skipped:raise FloatingPointError('Nonfinite gradient norm without accounted skip')
        if (index+1)%1000==0:
            diagnostics['gradient_norms']={n:float(p.grad.detach().double().norm()) if bool(p.grad.isfinite().all()) else None
                for n,p in base.named_parameters() if ctx.model.head_key(n) and p.grad is not None}
        return dict(loss=float(loss.detach()),skipped=skipped,scale=scaler.get_scale(),lookahead=opt.step_counter,
            learning_rate=opt.param_groups[0]['lr'],gradient_norm=gradient_norm,precision=precision,
            diagnostics=diagnostics,physical_counts=total,local_health=counts['health'])
    r.step=step

    def replay(iterator,count,device,rank,world,*,root_only=False):
        if type(count) is not int or count<0:raise ValueError('Invalid replay cursor')
        for start in range(0,count,100):
            if stopping(device,world):
                if rank==0:r.log('planned_stop_during_replay',batches=start,total=count,root_only=root_only,
                    previous_complete_checkpoint_retained=True,requires_reviewed_resume=True)
                raise SystemExit(75)
            def advance():
                for _ in range(min(100,count-start)):next(iterator)
            if root_only:r.root_call(advance,rank,world)
            else:r.all_call(advance,world)
            if rank==0 and (start+100)%10000==0:r.log('replay',batches=min(count,start+100),total=count,root_only=root_only)
    r.replay=replay
    return r
