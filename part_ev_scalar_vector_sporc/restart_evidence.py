"""Independent CPU reconstruction of every attempted restart transition."""
from pathlib import Path
from .restart_packets import Store,read_transcript,require,unpack,compare_points
from .restart_policy import PROFILE,VERSION,AUTHORITY

def joint_gradient_health(healths,skipped):
    require(healths and all(isinstance(h,dict) and isinstance(h.get('gradients'),dict) for h in healths),
        'Per-attempt restart health required')
    bad=[any(not v['finite'] for v in h['gradients'].values()) for h in healths]
    require(all(h['skipped']==skipped and h['gradient_overflow']==local for h,local in zip(healths,bad)),
        'Local gradient and joint skip health consistency')
    require(int(any(bad))==skipped,'Joint skip must follow any-rank nonfinite gradients')
    return bad

def validate(rows,root,identity,learning,*,cuda_bytes=None,actual=False):
    from part_ev_scalar_vector import restart as native,evidence as M
    from part_ev_gpu_scaling.benchmark import fixed_batch,split_batch
    from part_ev_screen.data import batch_fingerprint
    from .context import Context
    from .restart_probe import summary
    world=identity['world_size']
    require(identity['profile']==VERSION and world in (1,2),'Approved restart identity/world')
    if actual:require(world==2 and identity['execution']=='actual_A100_local' and type(cuda_bytes) is int and cuda_bytes>0,'Actual two-A100 restart authority required')
    else:require(identity['platform']=='cpu_test' and identity['authorizes_training'] is False,'CPU proof must be explicitly non-admitting')
    require(root is not None,'Raw restart proof root required')
    require(len(rows)==len(learning)==world and [r['rank'] for r in rows]==list(range(world)),'Complete ordered restart rank inventory')
    traces=[read_transcript(root,row['packet'],identity,rank) for rank,row in enumerate(rows)]
    store=Store(root,identity);ctx=Context();S=ctx.restart
    base=ctx.model.build_model(trim=False,checkpointed=False)
    used={};expected_inputs={}
    def snapshot(point):
        descriptor=point['numeric'];used[descriptor['file']]=descriptor
        value=store.snapshot(point);S.validate_payload(value,base,AUTHORITY,world=world,cuda_bytes=cuda_bytes)
        require(value['shared']['inventory']==ctx.model.inventory(base),'Prepared complete restart inventory')
        return value
    def peers(point,others):
        for p in others:
            require(p['numeric']==point['numeric'],'Restart rank numeric state disagreement')
            native.compare(unpack(p['metadata']),unpack(point['metadata']),exact=True)
    for trace in traces:
        require(set(trace)=={'profile','binding','rank','complete','initial_attempt','trials','checkpoints','initial'},'Closed restart transcript inventory')
        require([t['trial'] for t in trace['trials']]==PROFILE['trials'],'Complete ordered restart trials')
        require(set(trace['checkpoints'])=={'initial','middle'},'Both actual restart checkpoints required')
        for label,name in [('initial','initial.pt'),('middle','middle.pt')]:
            require(trace['checkpoints'][label]==store.checkpoint(name),'Changed/missing checkpoint file')
    peers(traces[0]['initial'],[t['initial'] for t in traces[1:]])
    initial=snapshot(traces[0]['initial']);origin=traces[0]['initial_attempt']
    require(type(origin) is int and 16<=origin<=64 and all(t['initial_attempt']==origin for t in traces),'Complete learning/restart boundary')
    expected_state=ctx.engine.initial_state()
    expected_state.update(step=origin,successful_updates=16,amp_skipped_steps=origin-16,train_batches_consumed=origin,
        exposure_train={'jets':20*origin},last_health=None)
    native.compare(initial['state'],expected_state,exact=True)
    for rank,learned in enumerate(learning):
        require(learned['rank']==rank and learned['attempts']==origin and learned['successful_updates']==16,'Authenticated learning boundary')
        scaler=initial['rank_states'][rank]['scaler'];enabled=bool(scaler)
        if actual:require(learned['initial_scale']==65536. and enabled,'Native initial scaler required')
        skipped,_,scale=M.history(learned['history'],origin,learned['initial_lookahead'],learned['initial_scale'],
            growth_tracker=learned['initial_growth_tracker'],enabled=enabled)
        require(origin-skipped==16,'Sixteen learning successes')
        if enabled:
            require(scaler['scale']==scale and scaler['_growth_tracker']==learned['history'][-1]['growth_tracker'],'Retained populated learning scaler')
        native.compare(initial['rank_states'][rank]['last_health'],learned['history'][0]['diagnostics'],exact=True)
    reference=traces[0]['trials'][0]
    require(12<=len(reference['updates'])<=64,'Bounded successful restart coverage')
    # Read one trial/rank at a time; numerical packets use a small LRU, not a
    # multi-GiB in-memory array of every trajectory.
    for rank,trace in enumerate(traces):
        for trial_index,trial in enumerate(trace['trials']):
            require(set(trial)=={'trial','restored','split','validation','updates','errors'},'Restart trial evidence coverage')
            if rank:require(trial['validation']==traces[0]['trials'][trial_index]['validation'],'Shared root validation evidence')
            previous=snapshot(trial['restored']);native.compare(previous,initial,exact=True)
            require(len(trial['updates'])==len(reference['updates']),'Complete matching attempted positions')
            state=dict(expected_state);errors={};successes=0;validated=False;split_seen=False
            for offset,row in enumerate(trial['updates']):
                require(set(row)=={'attempt','loss','skipped','lookahead','scale','growth_tracker','learning_rate','gradient_norm','exposure_counts','input_sha256','snapshot'},'Complete raw restart attempt')
                if trial['trial']=='resumed' and successes==3 and not split_seen:
                    split=trial['split'];require(set(split)=={'at_attempt','before','restored'} and split['at_attempt']==state['step'],'Successful-update split location')
                    before=snapshot(split['before']);native.compare(before,previous,exact=True)
                    restored=snapshot(split['restored']);native.compare(restored,before,exact=True)
                    previous=restored;split_seen=True
                require(type(row['skipped']) is int and row['skipped'] in (0,1) and row['attempt']==origin+offset+1,'Exact attempted-update sequence')
                require(M.finite(row['loss']) and row['learning_rate']==.001 and row['exposure_counts']=={'jets':10},'Finite CE/unchanged recipe/exposure')
                key=(rank,offset)
                if key not in expected_inputs:expected_inputs[key]=batch_fingerprint(split_batch(fixed_batch(10,7+offset%3),rank,world))
                require(row['input_sha256']==expected_inputs[key],'Original attempt-indexed restart fixture')
                current=snapshot(row['snapshot'])
                state=dict(state,step=state['step']+1,train_batches_consumed=state['train_batches_consumed']+1,
                    successful_updates=state['successful_updates']+1-row['skipped'],amp_skipped_steps=state['amp_skipped_steps']+row['skipped'],
                    exposure_train={'jets':state['exposure_train']['jets']+10})
                native.compare(current['state'],state,exact=True);successes=state['successful_updates']-16
                require(row['lookahead']==state['successful_updates']%6==current['shared']['optimizer']['step_counter'],'Lookahead follows successful updates')
                local_overflow=joint_gradient_health([p['last_health'] for p in current['rank_states']],row['skipped'])
                for private_before,private_after in zip(previous['rank_states'],current['rank_states']):
                    old,new=private_before['scaler'],private_after['scaler'];health=private_after['last_health']
                    require(health is not None,'Per-attempt restart health required')
                    M.require(health['events']==10//world and health['valid_particles']==10//world*(7+offset%3),'Actual local diagnostic population')
                    if old:
                        require(set(old)==set(new)=={'scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'},'Complete native scaler')
                        require(old['growth_factor']==new['growth_factor']==2. and old['backoff_factor']==new['backoff_factor']==.5 and old['growth_interval']==new['growth_interval']==2000,'Native scaler policy')
                        growth=0 if row['skipped'] else old['_growth_tracker']+1
                        scale=old['scale']/2 if row['skipped'] else old['scale']*2 if growth==2000 else old['scale']
                        if growth==2000:growth=0
                        require(new['scale']==row['scale']==scale and new['_growth_tracker']==row['growth_tracker']==growth,'Reconstructed native scaler progression')
                    else:require(not new and row['skipped']==0 and row['scale']==1. and row['growth_tracker']==0,'Disabled CPU scaler is not CUDA evidence')
                require((row['gradient_norm'] is None and local_overflow[rank]) or
                    (M.positive(row['gradient_norm']) and not local_overflow[rank]),'Recorded local unscaled gradient health')
                if row['skipped']:
                    for k in ('model','optimizer'):native.compare(current['shared'][k],previous['shared'][k],exact=True)
                if successes==4 and not validated:
                    validation=trial['validation']
                    require(set(validation)=={'attempt','successes','dtype','logits'} and validation['attempt']==row['attempt'] and validation['successes']==4 and validation['dtype']=='torch.float32','Fourth-success FP32 validation boundary')
                    require(len(validation['logits'])==10//world and all(len(v)==10 and all(M.finite(x) for x in v) for v in validation['logits']),'Finite complete diagnostic validation')
                    validated=True
                reference_row=trace['trials'][0]['updates'][offset]
                if trial_index:
                    for k in ('attempt','skipped','lookahead','scale','growth_tracker','learning_rate','exposure_counts','input_sha256'):
                        require(row[k]==reference_row[k],'Changed restart history: '+k)
                    require(abs(row['loss']-reference_row['loss'])<=min(2e-4,1e-4+1e-5*abs(reference_row['loss'])),'Original restart CE bound')
                    compare_points(S.compare,current,snapshot(reference_row['snapshot']),row['snapshot'],reference_row['snapshot'],errors)
                if rank:
                    peer=traces[0]['trials'][trial_index]['updates'][offset]
                    for k in ('attempt','skipped','scale','growth_tracker','lookahead','learning_rate','exposure_counts'):
                        require(row[k]==peer[k],'Joint rank restart decision/clock')
                    peers(peer['snapshot'],[row['snapshot']])
                require(successes<=12 and (successes!=12 or offset==len(trial['updates'])-1),'Stop at the twelfth successful update')
                previous=current
            require(successes==12 and validated,'Twelve successful updates and validation required')
            require((trial['trial']=='resumed' and split_seen) or (trial['trial']!='resumed' and trial['split'] is None),'Exactly one resumed split boundary')
            require(trial['errors']==errors,'Restart comparison summary differs from raw full states')
        require(rows[rank]==summary(trace,rows[rank]['packet']),'Restart rank summary differs from raw evidence')
    files=list((Path(root)/'states').glob('*'))
    require(len(files)==len(used)<=PROFILE['max_unique_states'] and {p.name for p in files}=={Path(n).name for n in used},'Complete referenced restart state inventory')
    require(sum(r['bytes'] for r in used.values())<=PROFILE['max_state_total_bytes'],'Restart numeric proof budget')
    return True
