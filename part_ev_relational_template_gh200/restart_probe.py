"""Bounded native-skip continuation; production arithmetic is not changed."""
from pathlib import Path
from .restart_policy import PROFILE,AUTHORITY,VERSION
from .restart_packets import Store,local_binding,require,compare_points,pack,unpack,canonical_errors

def summary(trace,packet):
    trials=[]
    for t in trace['trials']:
        rows=t['updates'];skips=sum(r['skipped'] for r in rows)
        trials.append(dict(trial=t['trial'],exact_restore=True,attempts=len(rows),successful_updates=len(rows)-skips,
            skips=skips,final_attempt=rows[-1]['attempt'],final_scale=rows[-1]['scale'],
            final_lookahead=rows[-1]['lookahead'],max_error=t['errors'].get('max_error',0.),
            max_tolerance_ratio=t['errors'].get('max_tolerance_ratio',0.)))
    return dict(profile=VERSION,passed=True,rank=trace['rank'],world_size=trace['binding']['world_size'],
        execution=trace['binding']['execution'],updates=12,initial_attempt=trace['initial_attempt'],
        initial_successful_updates=16,full_state=True,root_validation_boundary=True,trials=trials,packet=packet)

def run(ctx,base,ddp,opt,scaler,learned,device,rank,world,output,*,proof_binding=None):
    import torch
    from part_ev_fullscale.checkpoint import atomic_torch_save,trusted_load
    from part_ev_screen.data import batch_fingerprint
    from part_ev_screen.precision import model_precision
    from part_ev_relational_template import restart as native
    from part_ev_relational_template.observations import raw_capture
    from .restart import health_raw
    R=ctx.runtime;S=ctx.restart;output=Path(output)
    require(world in (1,2) and 0<=rank<world,'Restart rank/world')
    if device.type=='cuda':
        require(proof_binding is not None and proof_binding.get('execution')=='actual_GH200_local' and world==2,'Actual bound two-GH200 restart proof required')
    else:
        require(device.type=='cpu' and (proof_binding is None or proof_binding.get('platform')=='cpu_test'),
            'CPU restart execution cannot claim actual GPU authority')
    identity=proof_binding or local_binding(world,scaler.is_enabled(),
        fp16=learned['history'][0]['precision']['expected_activation_dtype']=='torch.float16')
    require(identity['profile']==VERSION and identity['world_size']==world,'Restart binding differs')
    store=Store(output,identity);origin=learned['attempts']
    require(learned['successful_updates']==16 and 16<=origin<=64,'Restart begins after sixteen learning successes')
    state=ctx.engine.initial_state()
    state.update(step=origin,successful_updates=16,amp_skipped_steps=origin-16,train_batches_consumed=origin,
        exposure_train={'jets':sum(r['exposure_counts']['jets'] for r in learned['history'])})
    private={k:torch.Generator().manual_seed(101+rank).get_state() for k in ('train','val')}
    trace=dict(profile=PROFILE,binding=identity,rank=rank,complete=False,initial_attempt=origin,
        trials=[],checkpoints={})
    position={}
    def point(snapshot):
        names={p['name'] for p in snapshot['shared']['inventory']}
        numeric=dict(model={k:snapshot['shared']['model'][k] for k in names},optimizer=snapshot['shared']['optimizer'])
        descriptor=R.root_call(lambda:store.write(numeric),rank,world)
        return store.point(snapshot,descriptor)
    def checkpoint(name,snapshot):
        def publish():
            require(not (output/name).exists(),'Fresh restart checkpoint required')
            atomic_torch_save(snapshot,output/name);return store.checkpoint(name)
        return R.root_call(publish,rank,world)
    try:
        initial=S.snapshot(base,opt,scaler,state,AUTHORITY,loader_generators=private,world=world)
        trace['initial']=point(initial);trace['checkpoints']['initial']=checkpoint('initial.pt',initial)
        references=[]
        for label in PROFILE['trials']:
            saved=R.all_call(lambda:trusted_load(output/'initial.pt'),world) if label in ('disk','resumed') else initial
            state=S.restore(saved,base,opt,scaler,AUTHORITY,rank=rank,world=world,apply_rng=True)
            S.exact_loaded(saved,base,opt,scaler,state,AUTHORITY,private,world)
            previous=S.snapshot(base,opt,scaler,state,AUTHORITY,loader_generators=private,world=world)
            trial=dict(trial=label,restored=point(previous),split=None,validation=None,updates=[],errors={})
            trace['trials'].append(trial);resumed=False;validated=False
            for offset in range(PROFILE['max_attempts']):
                position=dict(trial=label,offset=offset,attempt=state['step']+1,scale_before=scaler.get_scale())
                if R.stopping(device,world):raise TimeoutError('Incomplete stopped/deadline restart probe')
                successes=state['successful_updates']-16
                if label=='resumed' and successes==3 and not resumed:
                    before=point(previous);trace['checkpoints']['middle']=checkpoint('middle.pt',previous)
                    saved=R.all_call(lambda:trusted_load(output/'middle.pt'),world)
                    state=S.restore(saved,base,opt,scaler,AUTHORITY,rank=rank,world=world,apply_rng=True)
                    S.exact_loaded(saved,base,opt,scaler,state,AUTHORITY,private,world)
                    previous=S.snapshot(base,opt,scaler,state,AUTHORITY,loader_generators=private,world=world)
                    trial['split']=dict(at_attempt=state['step'],before=before,restored=point(previous));resumed=True
                raw=R.split_batch(R.fixed_batch(10,7+offset%3),rank,world);xs,y=R.tensors(raw,device)
                with raw_capture() as observations:
                    row=R.step(base,ddp,opt,scaler,xs,y,state['step'],world,audit=offset==0,observe=True)
                raw_values=R.gather(observations,world)
                state['step']+=1;state['train_batches_consumed']+=1
                state['successful_updates']+=1-row['skipped'];state['amp_skipped_steps']+=row['skipped']
                state['exposure_train']['jets']+=row['exposure_counts']['jets']
                if state['successful_updates']-16==4 and not validated:
                    base.eval()
                    def diagnostic():
                        with torch.no_grad(),model_precision(base,device,training=False):
                            logits=base(*xs)
                            require(bool(logits.isfinite().all()),'Nonfinite root-only diagnostic validation')
                            require(logits.dtype==torch.float32,'FP32 diagnostic validation required')
                            return dict(attempt=state['step'],successes=4,dtype=str(logits.dtype),logits=logits.cpu().tolist())
                    trial['validation']=R.root_call(diagnostic,rank,world);validated=True
                current=S.snapshot(base,opt,scaler,state,AUTHORITY,loader_generators=private,world=world)
                S.validate_payload(current,base,AUTHORITY,world=world)
                if row['skipped']:
                    names={n for n,_ in base.named_parameters()}
                    native.compare({n:current['shared']['model'][n] for n in names},
                        {n:previous['shared']['model'][n] for n in names},exact=True)
                    native.compare(current['shared']['optimizer'],previous['shared']['optimizer'],exact=True)
                    require(row['scale']==position['scale_before']/2 and row['growth_tracker']==0,'Native skipped scaler backoff')
                require(row['lookahead']==state['successful_updates']%6,'Successful-step Lookahead position')
                record={k:row[k] for k in ('attempt','loss','skipped','lookahead','scale','growth_tracker','learning_rate','gradient_norm','exposure_counts')}
                record.update(input_sha256=batch_fingerprint(raw),snapshot=point(current),raw_predicates=pack(raw_values),solver_execution=row['solver_execution'])
                trial['updates'].append(record)
                if label=='uninterrupted':references.append(record)
                else:
                    require(offset<len(references),'Restart attempt sequence longer than reference')
                    expected=references[offset]
                    for key in ('attempt','skipped','lookahead','scale','growth_tracker','learning_rate','exposure_counts','input_sha256'):
                        require(record[key]==expected[key],'Restart discrete history differs: '+key)
                    require(abs(row['loss']-expected['loss'])<=min(2e-4,1e-4+1e-5*abs(expected['loss'])),'Original restart CE bound')
                    with health_raw(raw_values,unpack(expected['raw_predicates'])):
                        compare_points(S.compare,current,store.snapshot(expected['snapshot']),record['snapshot'],expected['snapshot'],trial['errors'])
                previous=current
                if state['successful_updates']-16==12:break
            require(state['successful_updates']-16==12,'Restart did not reach twelve successes within 64 attempts')
            require(validated and (label!='resumed' or resumed),'Restart split/validation coverage')
            require(len(trial['updates'])==len(references),'Complete matching restart attempt sequence')
        for trial in trace['trials']:trial['errors']=canonical_errors(trial['errors'])
        trace['complete']=True
    except BaseException as error:
        trace.update(error=type(error).__name__+': '+str(error),failure_context=dict(position,scale_after=scaler.get_scale()))
        store.transcript(trace,rank)  # Rank-local failure write must not wait for a failed peer.
        raise
    packet=R.all_call(lambda:store.transcript(trace,rank),world)
    return summary(trace,packet)
