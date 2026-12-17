"""Independent CPU reconstruction of every attempted restart transition."""
from pathlib import Path
from .restart_packets import Store,read_transcript,require,unpack,compare_points,canonical_errors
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
    from part_ev_relational_template import restart as native,evidence as M
    from .restart import health_raw
    from part_ev_relational_template.runtime import fixed_batch
    from part_ev_ideas_sporc.runtime import split_batch
    from part_ev_screen.data import batch_fingerprint
    from .context import Context
    from .restart_probe import summary
    world=identity['world_size']
    require(identity['profile']==VERSION and world in (1,2),'Approved restart identity/world')
    if actual:require(world==2 and identity['execution']=='actual_GH200_local' and type(cuda_bytes) is int and cuda_bytes>0,'Actual two-GH200 restart authority required')
    else:require(identity['platform']=='cpu_test' and identity['authorizes_training'] is False,'CPU proof must be explicitly non-admitting')
    require(root is not None,'Raw restart proof root required')
    require(len(rows)==len(learning)==world and [r['rank'] for r in rows]==list(range(world)),'Complete ordered restart rank inventory')
    traces=[read_transcript(root,row['packet'],identity,rank) for rank,row in enumerate(rows)]
    store=Store(root,identity);ctx=Context();S=ctx.restart
    base=ctx.model.build_model(trim=False,checkpointed=False)
    from torch.nn.modules.batchnorm import _BatchNorm
    batchnorm={n+'.'+k for n,m in base.named_modules() if isinstance(m,_BatchNorm)
               for k in ('running_mean','running_var','num_batches_tracked')}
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
    import torch
    for rank,learned in enumerate(learning):
        require(learned['rank']==rank and learned['attempts']==origin and learned['successful_updates']==16,'Authenticated learning boundary')
        scaler=initial['rank_states'][rank]['scaler'];enabled=bool(scaler)
        require(enabled==identity['scaler_enabled'],'Declared restart scaler enablement')
        generators=initial['rank_states'][rank]['loader_generators']
        expected_generators={k:torch.Generator().manual_seed(101+rank).get_state() for k in ('train','val')}
        native.compare(generators,expected_generators,exact=True)
        native.compare(initial['rank_states'][rank]['modes'],native.modes(base),exact=True)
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
                require(set(row)=={'attempt','loss','skipped','lookahead','scale','growth_tracker','learning_rate','gradient_norm','exposure_counts','input_sha256','snapshot','raw_predicates','solver_execution'},'Complete raw restart attempt')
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
                route=row['solver_execution']
                require(set(route)=={'route','backend_calls','audited_outer_calls'},'Actual restart solver route inventory')
                require(route['route']==('exact_eager_audit' if offset==0 else 'compiled') and
                    ((route['backend_calls']==0 and route['audited_outer_calls']>=8) if offset==0 else
                     (route['backend_calls']>=32 and route['audited_outer_calls']==0)), 'Actual restart compiled/audit execution')
                raw_values=unpack(row['raw_predicates'])
                require(isinstance(raw_values,list) and len(raw_values)==world,'Both ranks raw predicate evidence')
                current=snapshot(row['snapshot'])
                for private,raw in zip(current['rank_states'],raw_values):
                    import numpy as np
                    require(set(raw)=={'saturated','near_zero'},'Complete raw relational predicate inventory')
                    for k in raw:
                        a=raw[k];h=private['last_health'][k]
                        predicate=np.abs(a)<=1e-10 if k=='near_zero' else (a<.01)|(a>.99)
                        require(a.dtype==np.float64 and a.size==h['population'] and int(predicate.sum())==h['count'], 'Raw threshold population/count')
                state=dict(state,step=state['step']+1,train_batches_consumed=state['train_batches_consumed']+1,
                    successful_updates=state['successful_updates']+1-row['skipped'],amp_skipped_steps=state['amp_skipped_steps']+row['skipped'],
                    exposure_train={'jets':state['exposure_train']['jets']+10})
                native.compare(current['state'],state,exact=True);successes=state['successful_updates']-16
                for name,_ in base.named_buffers():
                    a,b=current['shared']['model'][name],previous['shared']['model'][name]
                    if name in batchnorm:
                        if name.endswith('num_batches_tracked'):require(int(a)==int(b)+1,'Native BatchNorm forward counter must advance once')
                        elif name.endswith('running_var'):require(bool((a>=0).all()),'Native BatchNorm variance must remain nonnegative')
                    else:native.compare(a,b,exact=True)
                require(row['lookahead']==state['successful_updates']%6==current['shared']['optimizer']['step_counter'],'Lookahead follows successful updates')
                local_overflow=joint_gradient_health([p['last_health'] for p in current['rank_states']],row['skipped'])
                for private_before,private_after in zip(previous['rank_states'],current['rank_states']):
                    native.compare(private_after['loader_generators'],private_before['loader_generators'],exact=True)
                    old,new=private_before['scaler'],private_after['scaler'];health=private_after['last_health']
                    require(health is not None,'Per-attempt restart health required')
                    from part_ev_relational_template.health import validate as validate_health
                    validate_health(health)
                    require(health['population']==dict(jets=10//world,valid_particles=10//world*(7+offset%3),singletons=0),'Actual local diagnostic population')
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
                    names={n for n,_ in base.named_parameters()}
                    native.compare({n:current['shared']['model'][n] for n in names},
                        {n:previous['shared']['model'][n] for n in names},exact=True)
                    native.compare(current['shared']['optimizer'],previous['shared']['optimizer'],exact=True)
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
                    with health_raw(unpack(row['raw_predicates']),unpack(reference_row['raw_predicates'])):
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
            require(trial['errors']==canonical_errors(errors),'Restart comparison summary differs from raw full states')
        require(rows[rank]==summary(trace,rows[rank]['packet']),'Restart rank summary differs from raw evidence')
    files=list((Path(root)/'states').glob('*'))
    require(len(files)==len(used)<=PROFILE['max_unique_states'] and {p.name for p in files}=={Path(n).name for n in used},'Complete referenced restart state inventory')
    require(sum(r['bytes'] for r in used.values())<=PROFILE['max_state_total_bytes'],'Restart numeric proof budget')
    return True
