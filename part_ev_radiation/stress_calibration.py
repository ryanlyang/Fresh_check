"""Disposable full-capacity pilots: restore everything except a lower AMP scale.

No successful pilot update is retained; measured cases still require a finite,
non-skipped update. Invalid physical inputs/forward failures are never retried.
Production initialization, scaler behavior, tolerances and training are untouched.
"""
from copy import deepcopy
import math
from part_ev_fullscale.checkpoint import capture_rank_state
from . import runtime as R,restart as S
from .stress_policy import VERSION,MAX_ATTEMPTS


def measured_step(model,opt,scaler,values,labels,index,kind,*,amp):
    enabled=scaler.is_enabled()
    initial_scale=scaler.get_scale();history=[]
    proof=dict(version=VERSION,enabled=enabled,maximum_attempts=MAX_ATTEMPTS,
        initial_scale=initial_scale,measured_scale=initial_scale,history=history,
        exact_case_restoration=True,only_scale_changed=True,retained_pilot_updates=0)
    if enabled:
        anchor=S.cpu_copy(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
            rng=capture_rank_state(model),modes=S.modes(model)))
        names=set(dict(model.named_parameters()));scale=initial_scale
        def restore():
            model.load_state_dict(anchor['model'],strict=True);opt.load_state_dict(anchor['optimizer'])
            state=deepcopy(anchor['scaler']);state['scale']=scale
            if scale!=initial_scale:state['_growth_tracker']=0
            scaler.load_state_dict(state);S.restore_rng_modes(model,anchor)
            S.compare(S.cpu_copy(model.state_dict()),anchor['model'],exact=True)
            S.compare(S.cpu_copy(opt.state_dict()),anchor['optimizer'],exact=True)
            S.compare(scaler.state_dict(),state,exact=True)
            S.compare(capture_rank_state(model),anchor['rng'],exact=True)
            S.compare(S.modes(model),anchor['modes'],exact=True)
        settled=False
        try:
            for attempt in range(MAX_ATTEMPTS):
                if R.stopped():raise TimeoutError('Adversarial calibration deadline')
                restore();before=opt.step_counter
                result=R.step(model,opt,scaler,values,labels,index,amp=amp)
                direction=result['physics']['direction_failures']
                row=dict(attempt=attempt+1,loss=result['loss'],skipped=result['skipped'],scale_before=scale,
                    scale_after=result['scale'],gradient_norm=result['gradient_norm'],direction_failures=direction,
                    lookahead_before=before,lookahead_after=opt.step_counter,exact_restore=True,
                    optimizer_unchanged_on_skip=False)
                if result['skipped']:
                    S.compare(S.cpu_copy(dict(model.named_parameters())),{n:anchor['model'][n] for n in names},exact=True)
                    S.compare(S.cpu_copy(opt.state_dict()),anchor['optimizer'],exact=True)
                    row['optimizer_unchanged_on_skip']=True
                history.append(row);R.log('adversarial_calibration',kind=kind,**row)
                if direction:raise ValueError(f'Adversarial physical direction failure: kind={kind}, count={direction}')
                if kind=='coincident' and result['physics']['supported_pairs']:
                    raise ValueError('Collapsed adversarial axes did not gate the full head')
                if not result['skipped']:
                    if result['gradient_norm'] is None or not math.isfinite(result['gradient_norm']):
                        raise ValueError('Adversarial pilot has nonfinite unscaled gradients')
                    settled=True;break
                if result['scale']!=scale/2:raise ValueError('Adversarial skip without normal scaler backoff')
                scale=result['scale']
            if not settled:raise ValueError(f'Adversarial AMP calibration exhausted: kind={kind}, attempts={len(history)}, scale={scale}')
        finally:restore()
        proof['measured_scale']=scale
    # This is a separate update, replaying the restored case/RNG at its admitted
    # scale. Even one skip here is a failure, not a filtered timing sample.
    result=R.step(model,opt,scaler,values,labels,index,amp=amp)
    R.log('adversarial_measurement',kind=kind,loss=result['loss'],skipped=result['skipped'],
        scale_before=proof['measured_scale'],scale_after=result['scale'],physics=result['physics'])
    if result['skipped'] or result['physics']['direction_failures']:
        raise ValueError(f'Adversarial measured stress failed: kind={kind}, skipped={result["skipped"]}, '
                         f'direction_failures={result["physics"]["direction_failures"]}, scale={result["scale"]}')
    return result,proof
