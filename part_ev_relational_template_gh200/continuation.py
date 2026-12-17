"""Finite measured-cost allocation planning; scientific budget is never shortened."""
import math
from .config import POLICY

def recommend(timing,validation,io,cold,replay,metric_seconds,finite,launch,*,audit_seconds):
    single=launch.get('single_training_allocation',False)
    if type(single) is not bool:raise ValueError('Single-training-allocation policy must be boolean')
    tau=max(max(w['seconds']/w['steps'] for w in timing['training']['windows']),
            timing['stress']['seconds']/timing['stress']['measured_steps']+replay['train_seconds_per_batch'])
    tv=validation['seconds'];tr=io['restart_seconds'];tw=io['weights_seconds']
    limit=launch.get('allocation_limit_hours',launch['max_train_hours'])*3600
    chosen=None
    for segments in range(1,2 if single else POLICY['max_resumes']+2):
        boundaries=[math.ceil(i*1000000/segments) for i in range(segments+1)]
        replay_seconds=[];allocations=[]
        for start,stop in zip(boundaries,boundaries[1:]):
            replay_cost=start*replay['train_seconds_per_batch']+(start//20000*2500)*replay['val_seconds_per_batch']
            replay_seconds.append(replay_cost)
            checks=stop//20000-start//20000
            writes=math.ceil((stop-start)/1000)+2*checks+5
            # One interrupted check per boundary is conservatively re-executed;
            # it never becomes additional committed scientific exposure.
            work=(stop-start)*tau+(checks+int(start>0))*10*tv+writes*tr+(checks+1)*tw+cold+audit_seconds+replay_cost
            seconds=1.30*work+max(900,tr)
            allocations.append(math.ceil(seconds/60))
        m=segments-1
        total=1.30*(1000000*tau+(500+10*m)*tv+(1105+3*m)*tr+51*tw+segments*(cold+audit_seconds)+sum(replay_seconds))
        if max(allocations)*60<=limit and total<=launch['max_train_hours']*3600:
            chosen=dict(train_hours=math.ceil(total/3600),train_seconds=total,train_allocations_minutes=allocations,
                continuation_attempt_boundaries=boundaries,replay_seconds=replay_seconds,segments=segments,
                seconds_per_attempt=tau,margin=1.30,cold_start_seconds=cold,
                shutdown_margin_seconds=max(900,tr),
                validation_seconds=500*tv,interrupted_validation_allowance_seconds=10*m*tv,
                validation_commit_seconds=1.30*(10*tv+tr+tw),
                admission_audit_seconds=audit_seconds,write_seconds=(1105+3*m)*tr+51*tw)
            break
    if chosen is None:
        if single:raise ValueError('Full schedule infeasible in one reviewed allocation; no segmented fallback or shortened training')
        raise ValueError('Full schedule infeasible within reviewed cost and bounded allocation limits; never clamp')
    evaluation=max(5000000/128000*(validation['seconds']-validation['metric_seconds']),50*finite['processing_seconds'])
    evaluation+=50*(finite['write_seconds']+finite['read_seconds'])+io['weights_load_seconds']+metric_seconds+cold+audit_seconds
    evaluation=1.30*evaluation
    if math.ceil((evaluation+900)/3600)>launch['max_evaluate_hours'] or math.ceil((evaluation+900)/3600)*3600>limit:
        raise ValueError('Evaluation request exceeds reviewed/live allocation limit; reviewed chunk continuation is required')
    chosen.update(evaluate_hours=math.ceil((evaluation+900)/3600),evaluation_seconds=evaluation,
                  note='Measured full schedule; includes increasing replay and declared margin; excludes queue and unmeasured stalls.')
    if (not single or chosen['segments']!=1 or launch.get('production_walltime_minutes')!=28800
            or launch.get('allocation_limit_hours')!=480 or launch['max_train_hours']!=480):
        raise ValueError('Fixed two-node twenty-day single-allocation policy required')
    chosen['measured_required_train_allocations_minutes']=list(chosen['train_allocations_minutes'])
    chosen['train_allocations_minutes']=[28800]
    chosen['requested_train_walltime_minutes']=28800
    return chosen

def production_order(plan):
    allocations=plan['recommendation'].get('train_allocations_minutes')
    if allocations is None:return ['train','complete','evaluate','report']
    if not 1<=len(allocations)<=9 or any(type(x) is not int or x<=0 for x in allocations):
        raise ValueError('Invalid finite continuation schedule')
    train=['train'] if len(allocations)==1 else [f'train_{i:03d}' for i in range(len(allocations))]
    return train+['complete','evaluate','report']
