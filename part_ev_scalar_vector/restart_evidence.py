"""Independent reconstruction of the complete single-GH200 skip/restart proof."""
from pathlib import Path
from .restart_policy import PROFILE,VERSION,AUTHORITY
from .restart_packets import Store,read_transcript,require,compare_points


def validate(row,root,identity,learned,*,cuda_bytes=None,actual=False):
    from . import restart as S,runtime as R,evidence as M
    from .engine import initial_state
    from .model import build_model
    from .health import validate as health
    from .restart_probe import summary
    from part_ev_screen.data import batch_fingerprint
    require(identity.get('profile')==VERSION and identity.get('world_size')==1,'Single-rank restart profile required')
    if actual:require(identity.get('platform')=='tigris' and identity.get('execution')=='gh200'
        and type(cuda_bytes) is int and cuda_bytes>0,'Actual single-GH200 restart authority required')
    else:require(identity.get('platform')=='cpu_test' and identity.get('authorizes_training') is False,'CPU proof is non-admitting')
    require(root is not None,'Full raw restart proof root required')
    trace=read_transcript(root,row['packet'],identity,0);store=Store(root,identity);base=build_model(trim=False)
    require(set(trace)=={'profile','binding','rank','complete','initial_attempt','trials','checkpoints','initial'},'Closed restart transcript')
    require([t['trial'] for t in trace['trials']]==PROFILE['trials'],'Four ordered full restart trials')
    require(set(trace['checkpoints'])=={'initial','middle'},'Both physical checkpoints required')
    for label,name in (('initial','initial.pt'),('middle','middle.pt')):
        require(trace['checkpoints'][label]==store.checkpoint(name),'Changed or missing physical restart checkpoint')
    used={}
    def snapshot(point):
        used[point['numeric']['file']]=point['numeric'];value=store.snapshot(point)
        S.validate_payload(value,base,AUTHORITY,cuda_bytes=cuda_bytes);return value
    initial=snapshot(trace['initial']);origin=trace['initial_attempt']
    require(type(origin) is int and 16<=origin<=64 and learned['attempts']==origin
        and learned['successful_updates']==16,'Actual learning/restart origin')
    state0=initial_state();state0.update(step=origin,successful_updates=16,amp_skipped_steps=origin-16,train_batches_consumed=origin)
    S.compare(initial['state'],state0,exact=True)
    enabled=bool(initial['scaler'])
    if actual:require(enabled and learned['initial_scale']==65536.,'Native CUDA scaler initialization required')
    skipped,_,scale=M.history(learned['history'],origin,learned['initial_lookahead'],learned['initial_scale'],enabled=enabled)
    require(origin-skipped==16,'Sixteen actual learning successes')
    if enabled:require(initial['scaler']['scale']==scale
        and initial['scaler']['_growth_tracker']==learned['history'][-1]['growth_tracker'],'Populated learning scaler handoff')
    reference=trace['trials'][0];require(12<=len(reference['updates'])<=64,'Bounded twelve-success restart coverage')
    hashes=[batch_fingerprint(R.fixed_batch(10,7+i%3)) for i in range(len(reference['updates']))]
    for index,trial in enumerate(trace['trials']):
        require(set(trial)=={'trial','restored','split','validation','updates','errors'},'Closed restart trial inventory')
        previous=snapshot(trial['restored']);S.compare(previous,initial,exact=True)
        require(len(trial['updates'])==len(reference['updates']),'Matching attempted restart coverage')
        state=dict(state0);errors={};successes=0;validated=False;split_seen=False
        for offset,record in enumerate(trial['updates']):
            require(set(record)=={'attempt','loss','skipped','lookahead','scale','growth_tracker','learning_rate',
                'gradient_norm','input_sha256','snapshot'},'Complete attempted restart record')
            if trial['trial']=='resumed' and successes==3 and not split_seen:
                split=trial['split'];require(set(split)=={'at_attempt','before','restored'} and split['at_attempt']==state['step'],'Third-success disk split')
                before=snapshot(split['before']);S.compare(before,previous,exact=True)
                restored=snapshot(split['restored']);S.compare(restored,before,exact=True);previous=restored;split_seen=True
            require(type(record['skipped']) is int and record['skipped'] in (0,1)
                and record['attempt']==origin+offset+1 and record['input_sha256']==hashes[offset]
                and M.finite(record['loss']) and record['learning_rate']==.001,'Exact attempt/input/LR history')
            current=snapshot(record['snapshot']);observed=current['state']['last_health'];health(observed)
            bad=any(not v['finite'] for v in observed['gradients'].values())
            require(record['skipped']==int(bad) and observed['gradient_overflow']==bad
                and observed['skipped']==record['skipped'],'Actual nonfinite-gradient skip decision')
            require(observed['events']==10 and observed['valid_particles']==10*(7+offset%3),'Exact diagnostic population')
            require((record['gradient_norm'] is None and bad) or (M.positive(record['gradient_norm']) and not bad),'Unscaled gradient health')
            state.update(step=state['step']+1,train_batches_consumed=state['train_batches_consumed']+1,
                successful_updates=state['successful_updates']+1-record['skipped'],amp_skipped_steps=state['amp_skipped_steps']+record['skipped'],
                last_health=observed)
            S.compare(current['state'],state,exact=True);successes=state['successful_updates']-16
            require(record['lookahead']==state['successful_updates']%6==current['optimizer']['step_counter'],'Successful-step Lookahead clock')
            old,new=previous['scaler'],current['scaler']
            if old:
                require(set(old)==set(new)=={'scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'},'Complete scaler state')
                require(old['growth_factor']==new['growth_factor']==2. and old['backoff_factor']==new['backoff_factor']==.5
                    and old['growth_interval']==new['growth_interval']==2000,'Unchanged native scaler policy')
                growth=0 if record['skipped'] else old['_growth_tracker']+1
                expected_scale=old['scale']/2 if record['skipped'] else old['scale']*2 if growth==2000 else old['scale']
                if growth==2000:growth=0
                require(new['scale']==record['scale']==expected_scale and new['_growth_tracker']==record['growth_tracker']==growth,'Native scaler progression')
            else:require(not new and not record['skipped'] and record['scale']==1. and record['growth_tracker']==0,'Disabled CPU scaler cannot simulate CUDA skips')
            if record['skipped']:
                for key in ('model','optimizer'):S.compare(current[key],previous[key],exact=True)
            if successes==4 and not validated:
                v=trial['validation'];require(set(v)=={'attempt','successes','dtype','logits'} and v['attempt']==record['attempt']
                    and v['successes']==4 and v['dtype']=='torch.float32' and len(v['logits'])==10
                    and all(len(j)==10 and all(M.finite(x) for x in j) for j in v['logits']),'Fourth-success complete FP32 validation')
                validated=True
            if index:
                expected=reference['updates'][offset]
                for key in ('attempt','skipped','lookahead','scale','growth_tracker','learning_rate','input_sha256'):
                    require(record[key]==expected[key],'Exact recomputed restart history: '+key)
                require(abs(record['loss']-expected['loss'])<=min(2e-4,1e-4+1e-5*abs(expected['loss'])),'Original restart CE bound')
                compare_points(S.compare,current,snapshot(expected['snapshot']),record['snapshot'],expected['snapshot'],errors)
            require(successes<=12 and (successes!=12 or offset==len(trial['updates'])-1),'Stop exactly at twelve successful updates')
            previous=current
        require(successes==12 and validated,'Complete success/validation coverage')
        require(split_seen==(trial['trial']=='resumed') and (split_seen or trial['split'] is None),'Exactly one resumed disk split')
        require(trial['errors']==errors,'Restart error summary differs from raw state comparisons')
    require(row==summary(trace,row['packet']),'Summary differs from complete raw restart evidence')
    files=list((Path(root)/'states').glob('*'))
    require(len(files)==len(used)<=PROFILE['max_unique_states'] and {p.name for p in files}=={Path(n).name for n in used},'Complete bounded referenced state inventory')
    require(sum(d['bytes'] for d in used.values())<=PROFILE['max_state_total_bytes'],'Restart proof storage ceiling')
    return True
