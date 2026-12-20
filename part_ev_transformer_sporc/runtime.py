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
from .context import context
from part_ev_transformer_sporc.normalization import convert


def create(ctx):
    r=distributed_core(ctx);root=r.root_call;r.ATTEMPT_LIMIT=None;r.LAST_HEALTH=None
    native=ctx.source("runtime");r.parameter_digest=native.parameter_digest
    r.fixed_batch=native.fixed_batch;r.tensors=native.tensors
    finite_state=native.finite_state;local_health=native.input_health
    collect=ctx.observations.collect;validate_health=ctx.source("health").validate
    def root_call(action,rank,world):
        saved=copy_context();return root(lambda:saved.run(action),rank,world)
    r.root_call=root_call
    def stopped():
        marker=os.environ.get('EVTRANSFORMER_SPORC_STOP_FILE')
        return r.STOP or time.monotonic()>=r.DEADLINE or bool(marker and __import__('pathlib').Path(marker).exists())
    r.stopped=stopped;r.stopping=lambda device,world:not r.agree(not stopped(),device,world)
    def fresh(arm,device,world,*,trim=True,checkpointed=True,training_world=None):
        r.LAST_HEALTH=None
        r.seed_everything(101)
        base=ctx.model.build_model(arm,trim=trim,checkpointed=checkpointed).to(device)
        if world not in (1,2) or training_world not in (None,2):raise ValueError('Fixed SPORC two-rank training')
        if world==2:
            if device.type=='cpu':convert(base,cpu_equations=True)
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
        enabled=audit or (index+1)%1000==0
        observer=collect(enabled,identity=index+1) if ctx.C.METHOD=="reciprocal_refinement" else collect(enabled)
        with observer as observations,(
                audit_precision(base,expected_dtype=expected,gradient_buckets=buckets) if audit else nullcontext()) as precision:
            def forward():
                with model_precision(base,device,training=amp):return torch.nn.functional.cross_entropy(model(*values).float(),truth)
            loss=r.all_call(forward,world)
            bn_after_forward={n:m.num_batches_tracked.clone() for n,m in base.named_modules() if isinstance(m,torch.nn.BatchNorm1d)}
            if not r.agree(bool(loss.isfinite()),device,world):raise FloatingPointError('Nonfinite rank CE; no backward/update')
            with torch.profiler.record_function('backward'),backward_phase():
                scaler.scale(loss).backward();scaler.unscale_(opt)
                if inject_overflow and (world==1 or __import__('torch').distributed.get_rank()==0):
                    next(p.grad for p in base.parameters() if p.grad is not None).fill_(float('inf'))
        if any(not torch.equal(m.num_batches_tracked,bn_after_forward[n]) for n,m in base.named_modules() if isinstance(m,torch.nn.BatchNorm1d)):raise ValueError("Recomputation advanced BN counters")
        grads=[p.grad for p in base.parameters() if p.grad is not None]
        norm=torch.stack([g.detach().float().norm() for g in grads]).norm()
        with torch.profiler.record_function('optimizer'):skipped=r.optimizer_step(opt,scaler,list(base.parameters()),device,world)
        if not r.agree(finite_state(base.state_dict()),device,world):raise FloatingPointError('Nonfinite master parameter')
        mechanism_statistics=None
        if observations is not None and ctx.precision.candidate(base):
            if not r.agree(finite_state(opt.state_dict()),device,world):raise FloatingPointError('Nonfinite complete Ranger state')
            counters={n:int(m.num_batches_tracked) for n,m in base.named_modules() if isinstance(m,torch.nn.BatchNorm1d)}
            if ctx.C.METHOD=='measurement_axial':
                schema='measurement_axial_health_v1';valid=int(values[3].bool().sum());singletons=int((values[3].bool().sum(-1)==1).sum())
            elif ctx.C.METHOD=='sparse_code':
                schema='sparse_code_health_v2';occupancy=observations.pop('descriptive',{});valid=int(occupancy['0']['tokens']);singletons=int(occupancy['0']['singletons'])
            else:
                schema='mixed_cayley_health_v1' if ctx.C.METHOD=='mixed_orthogonal' else 'reciprocal_refinement_health_v1'
                key='4' if ctx.C.METHOD=='mixed_orthogonal' else '0';pop=observations['blocks'][key]['all_jet'];valid=pop['valid_particles'];singletons=pop['singletons']
            observations.update(schema=schema,attempt=next(iter(counters.values())),events=len(truth),valid_particles=valid,singletons=singletons,
                gradient_overflow=not bool(norm.isfinite()),skipped=skipped,bn_counters=counters,
                gradients={n:dict(norm=float(p.grad.detach().float().norm()) if bool(p.grad.isfinite().all()) else None,
                    elements=p.numel(),finite=bool(p.grad.isfinite().all())) for n,p in base.named_parameters() if p.grad is not None})
            r.all_call(lambda:validate_health(observations),world);r.LAST_HEALTH=observations
            if ctx.C.METHOD=='sparse_code':
                mechanism_statistics=r.all_call(lambda:ctx.source('health').summary(observations,occupancy),world)
        counts=sum(r.gather(len(truth),world))
        return dict(attempt=index+1,loss=float(loss.detach()),skipped=skipped,scale=scaler.get_scale(),
            growth_tracker=scaler.state_dict().get('_growth_tracker',0),lookahead=opt.step_counter,
            learning_rate=opt.param_groups[0]['lr'],gradient_norm=float(norm) if bool(norm.isfinite()) else None,
            precision=precision,diagnostics=observations,mechanism_statistics=mechanism_statistics,exposure_counts={'jets':counts})
    r.step=step
    def health_bytes(row):
        import io
        buffer=io.BytesIO();torch.save(row,buffer);size=buffer.tell()
        if size>8*2**20:raise ValueError('Per-rank sampled health exceeded reserved bound')
        return size
    r.health_bytes=health_bytes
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

def parameter_digest(model):return context().source('runtime').parameter_digest(model)
