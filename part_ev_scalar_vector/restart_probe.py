"""Bounded single-GH200 native-skip probe; production steps are unchanged."""
from copy import deepcopy
from pathlib import Path
from .restart_policy import PROFILE,VERSION,AUTHORITY
from .restart_packets import Store,local_binding,require,compare_points


def summary(trace,packet):
    trials=[]
    for trial in trace['trials']:
        rows=trial['updates'];skips=sum(r['skipped'] for r in rows)
        trials.append(dict(trial=trial['trial'],exact_restore=True,attempts=len(rows),successful_updates=len(rows)-skips,
            skips=skips,final_attempt=rows[-1]['attempt'],final_scale=rows[-1]['scale'],
            final_lookahead=rows[-1]['lookahead'],max_error=trial['errors'].get('max_error',0.),
            max_tolerance_ratio=trial['errors'].get('max_tolerance_ratio',0.)))
    return dict(profile=VERSION,passed=True,rank=0,execution=trace['binding']['execution'],updates=12,
        initial_attempt=trace['initial_attempt'],initial_successful_updates=16,full_state=True,
        validation_boundaries=1,health_compared=True,trials=trials,packet=packet)


def run(model,opt,scaler,device,directory,learned,*,proof_binding=None):
    import torch
    from . import runtime as R,restart as S
    from .engine import initial_state
    from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
    from part_ev_screen.data import batch_fingerprint
    from part_ev_screen.precision import model_precision
    if device.type=='cuda':
        require(proof_binding is not None and proof_binding.get('platform')=='tigris'
            and proof_binding.get('execution')=='gh200' and proof_binding.get('world_size')==1,
            'Actual bound single-GH200 restart proof required')
    else:require(device.type=='cpu' and (proof_binding is None or proof_binding.get('platform')=='cpu_test'),
        'CPU restart proof cannot claim GPU authority')
    identity=proof_binding or local_binding(1,scaler.is_enabled())
    require(identity['profile']==VERSION and identity['world_size']==1,'Single-GH200 restart binding differs')
    require(learned is not None and learned['successful_updates']==16,'Actual populated learning history required')
    origin=learned['attempts'];require(16<=origin<=64 and len(learned['history'])==origin,'Bounded learning origin')
    require(origin-sum(r['skipped'] for r in learned['history'])==16,'Learning attempt/success accounting')
    state=initial_state();state.update(step=origin,successful_updates=16,amp_skipped_steps=origin-16,train_batches_consumed=origin)
    directory=Path(directory);store=Store(directory,identity);position={}
    trace=dict(profile=PROFILE,binding=identity,rank=0,complete=False,initial_attempt=origin,trials=[],checkpoints={})
    def point(saved):return store.point(saved,store.write({k:saved[k] for k in ('model','optimizer')}))
    def save(name,saved):
        require(not (directory/name).exists(),'Fresh restart checkpoint required')
        atomic_torch_save(saved,directory/name);return store.checkpoint(name)
    try:
        initial=S.snapshot(model,opt,scaler,state,AUTHORITY)
        trace['initial']=point(initial);trace['checkpoints']['initial']=save('initial.pt',initial);reference=[]
        for label in PROFILE['trials']:
            source=trusted_load(directory/'initial.pt') if label in ('disk','resumed') else initial
            state=S.restore(source,model,opt,scaler,AUTHORITY)
            previous=S.snapshot(model,opt,scaler,state,AUTHORITY);S.compare(previous,source,exact=True)
            trial=dict(trial=label,restored=point(previous),split=None,validation=None,updates=[],errors={})
            trace['trials'].append(trial);resumed=False;validated=False
            for offset in range(PROFILE['max_attempts']):
                if R.stopped():raise TimeoutError('Incomplete stopped/deadline restart probe')
                position=dict(trial=label,offset=offset,attempt=state['step']+1,scale_before=scaler.get_scale())
                if label=='resumed' and state['successful_updates']-16==3 and not resumed:
                    before=point(previous);trace['checkpoints']['middle']=save('middle.pt',previous)
                    state=S.restore(trusted_load(directory/'middle.pt'),model,opt,scaler,AUTHORITY)
                    restored=S.snapshot(model,opt,scaler,state,AUTHORITY);S.compare(restored,previous,exact=True)
                    trial['split']=dict(at_attempt=state['step'],before=before,restored=point(restored));resumed=True
                raw=R.fixed_batch(10,7+offset%3);xs,y=R.tensors(raw,device)
                row=R.step(model,opt,scaler,xs,y,state['step'],amp=device.type=='cuda',audit=True)
                state.update(step=state['step']+1,train_batches_consumed=state['train_batches_consumed']+1,
                    successful_updates=state['successful_updates']+1-row['skipped'],
                    amp_skipped_steps=state['amp_skipped_steps']+row['skipped'],last_health=deepcopy(row['diagnostics']))
                if state['successful_updates']-16==4 and not validated:
                    with torch.no_grad(),model_precision(model,device,training=False):
                        model.eval();logits=model(*xs)
                        require(logits.dtype==torch.float32 and bool(logits.isfinite().all()),'Finite FP32 diagnostic validation required')
                    trial['validation']=dict(attempt=state['step'],successes=4,dtype=str(logits.dtype),logits=logits.cpu().tolist());validated=True
                current=S.snapshot(model,opt,scaler,state,AUTHORITY);S.validate_payload(current,model,AUTHORITY)
                if row['skipped']:
                    for key in ('model','optimizer'):S.compare(current[key],previous[key],exact=True)
                    require(row['scale']==position['scale_before']/2 and row['growth_tracker']==0,'Exact native skipped scaler backoff')
                record={k:row[k] for k in ('attempt','loss','skipped','lookahead','scale','growth_tracker','learning_rate','gradient_norm')}
                record.update(input_sha256=batch_fingerprint(raw),snapshot=point(current));trial['updates'].append(record)
                require(row['lookahead']==state['successful_updates']%6,'Successful-step Lookahead position')
                if label=='uninterrupted':reference.append(record)
                else:
                    require(offset<len(reference),'Longer restart sequence than reference');expected=reference[offset]
                    for key in ('attempt','skipped','lookahead','scale','growth_tracker','learning_rate','input_sha256'):
                        require(record[key]==expected[key],'Exact restart discrete history: '+key)
                    require(abs(row['loss']-expected['loss'])<=min(2e-4,1e-4+1e-5*abs(expected['loss'])),'Original restart CE bound')
                    compare_points(S.compare,current,store.snapshot(expected['snapshot']),record['snapshot'],expected['snapshot'],trial['errors'])
                previous=current
                if state['successful_updates']-16==12:break
            require(state['successful_updates']-16==12,'Restart did not reach twelve successes within 64 attempts')
            require(validated and (label!='resumed' or resumed) and len(trial['updates'])==len(reference),'Complete restart/validation coverage')
        trace['complete']=True
    except BaseException as error:
        trace.update(error=type(error).__name__+': '+str(error),failure_context=dict(position,scale_after=scaler.get_scale()))
        store.transcript(trace,0);raise
    return summary(trace,store.transcript(trace,0))
