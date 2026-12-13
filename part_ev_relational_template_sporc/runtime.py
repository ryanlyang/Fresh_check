"""Two-rank DDP with joint overflow decisions and unchanged CE/Ranger arithmetic."""
from contextlib import nullcontext
from contextvars import copy_context
import os
import time
import torch
from part_ev_ideas_sporc.runtime import create as distributed_core
from part_ev_fullscale.optimizer import build_optimizer
from part_ev_fullscale.protocol import learning_rate
from part_ev_screen.precision import model_precision
from .precision import audit_precision,backward_phase,bucket_inventory
from part_ev_relational_template.observations import collect
from part_ev_relational_template.runtime import parameter_digest,finite_state,input_health as local_health,fixed_batch
from part_ev_relational_template.health import validate as validate_health

def create(ctx):
    r=distributed_core(ctx);root=r.root_call;r.ATTEMPT_LIMIT=None;r.LAST_HEALTH=None
    r.parameter_digest=parameter_digest;r.fixed_batch=fixed_batch
    def root_call(action,rank,world):
        saved=copy_context();return root(lambda:saved.run(action),rank,world)
    r.root_call=root_call
    def stopped():
        marker=os.environ.get('EVRELATIONAL_SPORC_STOP_FILE')
        return r.STOP or time.monotonic()>=r.DEADLINE or bool(marker and __import__('pathlib').Path(marker).exists())
    r.stopped=stopped;r.stopping=lambda device,world:not r.agree(not stopped(),device,world)
    def fresh(arm,device,world,*,trim=True,checkpointed=True,training_world=None):
        r.LAST_HEALTH=None
        r.seed_everything(101)
        base=ctx.model.build_model(arm,trim=trim,checkpointed=checkpointed).to(device)
        if world not in (1,2) or training_world not in (None,2):raise ValueError('Fixed SPORC two-rank training')
        if world==2:
            kwargs=dict(find_unused_parameters=False,gradient_as_bucket_view=True)
            if device.type=='cuda':kwargs.update(device_ids=[device.index],output_device=device.index)
            model=torch.nn.parallel.DistributedDataParallel(base,**kwargs)
        else:model=base
        return base,model,build_optimizer(base,ctx.config.recipe()),torch.amp.GradScaler(device.type,enabled=device.type=='cuda')
    r.fresh=fresh
    def step(base,model,opt,scaler,values,truth,index,world,*,audit=False,amp=True,inject_overflow=False):
        device=truth.device;r.input_health(values,device,world)
        r.all_call(lambda:local_health(values,truth),world)
        base.train();opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:group['lr']=learning_rate(index,ctx.config.recipe())
        expected=torch.float16 if amp and device.type=='cuda' else torch.float32
        buckets=r.all_call(lambda:bucket_inventory(model,world),world) if audit else ()
        with collect(audit or (index+1)%1000==0) as observations,(
                audit_precision(base,expected_dtype=expected,gradient_buckets=buckets) if audit else nullcontext()) as precision:
            def forward():
                with model_precision(base,device,training=amp):return torch.nn.functional.cross_entropy(model(*values).float(),truth)
            loss=r.all_call(forward,world)
            if not r.agree(bool(loss.isfinite()),device,world):raise FloatingPointError('Nonfinite rank CE; no backward/update')
            with torch.profiler.record_function('backward'),backward_phase():
                scaler.scale(loss).backward();scaler.unscale_(opt)
                if inject_overflow and (world==1 or __import__('torch').distributed.get_rank()==0):
                    next(p.grad for p in base.parameters() if p.grad is not None).fill_(float('inf'))
        grads=[p.grad for p in base.parameters() if p.grad is not None]
        norm=torch.stack([g.detach().float().norm() for g in grads]).norm()
        with torch.profiler.record_function('optimizer'):skipped=r.optimizer_step(opt,scaler,list(base.parameters()),device,world)
        if not r.agree(finite_state(dict(base.named_parameters())),device,world):raise FloatingPointError('Nonfinite master parameter')
        if observations is not None and hasattr(base.mod,'relational_template'):
            observations.update(schema='relational_template_health_v1',trajectory='relational_template_trajectory_v1',gradient_overflow=not bool(norm.isfinite()),skipped=skipped,
                gradients={n:dict(norm=float(p.grad.detach().float().norm()) if bool(p.grad.isfinite().all()) else None,
                    elements=p.numel(),finite=bool(p.grad.isfinite().all())) for n,p in base.named_parameters() if p.grad is not None})
            r.all_call(lambda:validate_health(observations),world);r.LAST_HEALTH=observations
        counts=sum(r.gather(len(truth),world))
        return dict(attempt=index+1,loss=float(loss.detach()),skipped=skipped,scale=scaler.get_scale(),
            growth_tracker=scaler.state_dict().get('_growth_tracker',0),lookahead=opt.step_counter,
            learning_rate=opt.param_groups[0]['lr'],gradient_norm=float(norm) if bool(norm.isfinite()) else None,
            precision=precision,diagnostics=observations,exposure_counts={'jets':counts})
    r.step=step
    def replay(iterator,count,device,rank,world,*,root_only=False):
        if type(count) is not int or count<0:raise ValueError('Invalid committed replay cursor')
        for start in range(0,count,100):
            if r.stopping(device,world):raise SystemExit(75)
            def advance():
                for _ in range(min(100,count-start)):next(iterator)
            if root_only:r.root_call(advance,rank,world)
            else:r.all_call(advance,world)
    r.replay=replay
    return r

def fresh(arm,device,**kwargs):
    from .context import context
    base,model,opt,scaler=context().runtime.fresh(arm,device,1,**kwargs)
    return base,opt,scaler
