"""Disposable CE/Ranger probe step; original arithmetic with the v2 observer.

No production entry point. Keep this body equivalent to the frozen original
runtime.step; the precision observer is the only changed dependency. Tests
compare populated optimizer/scaler, parameters, buffers, gradients and RNG.
"""
from contextlib import nullcontext
import torch
from part_ev_reciprocal_refinement import runtime as R
from part_ev_reciprocal_refinement.observations import collect
from part_ev_reciprocal_refinement.precision import backward_phase
from part_ev_screen.precision import model_precision
from .precision import audit_precision


def step(model,optimizer,scaler,values,labels,index,*,audit=False,amp=True,inject_overflow=False):
    R.input_health(values,labels);model.train();optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:group['lr']=R.learning_rate(index,R.recipe())
    expected=torch.float16 if amp and labels.device.type=='cuda' else torch.float32
    with collect(audit or (index+1)%1000==0,identity=index+1) as diagnostics,(
            audit_precision(model,expected_dtype=expected) if audit else nullcontext()) as precision:
        with model_precision(model,labels.device,training=amp):
            logits=model(*values)
            loss=torch.nn.functional.cross_entropy(logits.float(),labels)
        bn_after_forward={n:m.num_batches_tracked.clone() for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm1d)}
        if not bool(loss.isfinite()):raise FloatingPointError('Nonfinite loss; no backward/update')
        scale=scaler.get_scale()
        with torch.profiler.record_function('backward'),backward_phase():
            scaler.scale(loss).backward()
            if inject_overflow:
                if not scaler.is_enabled():raise ValueError('Overflow probe requires an enabled scaler')
                next(p.grad for p in model.parameters() if p.grad is not None).fill_(float('inf'))
            scaler.unscale_(optimizer)
    gradients=[p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    norm=torch.stack(gradients).norm();healthy=bool(norm.isfinite())
    if not scaler.is_enabled() and not healthy:raise FloatingPointError('Nonfinite unscaled gradient')
    for name,module in model.named_modules():
        if isinstance(module,torch.nn.BatchNorm1d) and not torch.equal(module.num_batches_tracked,bn_after_forward[name]):
            raise ValueError('Checkpoint backward advanced BatchNorm: '+name)
    before_counter=optimizer.step_counter
    with torch.profiler.record_function('optimizer'):
        scaler.step(optimizer);scaler.update()
    skipped=int(optimizer.step_counter==before_counter)
    if skipped!=int(scaler.get_scale()<scale):raise ValueError('Observed Ranger call disagrees with scaler skip')
    if not healthy and not skipped:raise FloatingPointError('Gradient overflow without scaler recovery')
    if not R.finite_state(model.state_dict()):raise FloatingPointError('Nonfinite model parameter/buffer')
    occupancy=None
    if diagnostics is not None and getattr(model,'refinement_arm','control')=='reciprocal':
        if not R.finite_state(optimizer.state_dict()):raise FloatingPointError('Nonfinite complete Ranger state')
        occupancy={key:value['all_jet'] for key,value in diagnostics['blocks'].items()}
        actual_counters={n:int(m.num_batches_tracked) for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm1d)}
        diagnostics.update(schema='reciprocal_refinement_health_v1',attempt=next(iter(actual_counters.values())),events=len(labels),valid_particles=occupancy['0']['valid_particles'],
            singletons=occupancy['0']['singletons'],gradient_overflow=not healthy,skipped=skipped,
            gradients={n:dict(norm=float(p.grad.detach().float().norm()) if bool(p.grad.isfinite().all()) else None,
                elements=p.numel(),finite=bool(p.grad.isfinite().all())) for n,p in model.named_parameters() if p.grad is not None},
            bn_counters=actual_counters)
        from part_ev_reciprocal_refinement.health import validate
        validate(diagnostics)
    return dict(attempt=index+1,loss=float(loss.detach()),skipped=skipped,scale=scaler.get_scale(),
        growth_tracker=scaler.state_dict().get('_growth_tracker',0),
        lookahead=optimizer.step_counter,learning_rate=optimizer.param_groups[0]['lr'],
        gradient_norm=float(norm) if healthy else None,precision=precision,diagnostics=diagnostics,refinement_statistics=occupancy)
