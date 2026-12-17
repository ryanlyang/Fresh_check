"""Measured finite allocation chain; no shortened scientific schedule."""
import math
from .config import POLICY

def recommend(timing,validation,io,cold,replay,metric_seconds,finite,launch,*,audit_seconds):
    tau=max(max(w['seconds']/w['steps'] for w in timing['training']['windows']),
      timing['stress']['seconds']/timing['stress']['measured_steps']+replay['train_seconds_per_batch'])
    tv,tr,tw=validation['seconds'],io['restart_seconds'],io['weights_seconds']
    limit=launch['allocation_limit_hours']*3600
    if launch.get('single_training_allocation',False):maximum=1
    else:maximum=POLICY['max_resumes']+1
    chosen=None
    for k in range(1,maximum+1):
        boundaries=[math.ceil(i*1000000/k) for i in range(k+1)];allocations=[];replays=[]
        for start,stop in zip(boundaries,boundaries[1:]):
            rc=start*replay['train_seconds_per_batch']+2500*(start//20000)*replay['val_seconds_per_batch'];replays.append(rc)
            checks=stop//20000-start//20000
            periodic=stop//1000-start//1000
            writes=periodic+2*checks+2*int(start>0)+6
            work=(stop-start)*tau+(checks+int(start>0))*10*tv+writes*tr+(checks+1+int(start>0))*tw+cold+audit_seconds+rc
            allocations.append(math.ceil((1.3*work+max(900,tr))/60))
        m=k-1
        projection=1.3*(1e6*tau+(500+10*m)*tv+(1120+10*m)*tr+(51+m)*tw+k*(cold+audit_seconds)+sum(replays))
        requested=sum(allocations)*60
        if max(allocations)*60<=limit and max(requested,projection)<=launch['max_train_hours']*3600:
            chosen=dict(train_hours=math.ceil(requested/3600),train_seconds=projection,requested_train_seconds=requested,
              train_allocations_minutes=allocations,continuation_attempt_boundaries=boundaries,
              replay_seconds=replays,segments=k,seconds_per_attempt=tau,margin=1.3,
              cold_start_seconds=cold,shutdown_margin_seconds=max(900,tr),validation_seconds=500*tv,
              interrupted_validation_allowance_seconds=10*m*tv,admission_audit_seconds=audit_seconds,
              write_seconds=(1120+10*m)*tr+(51+m)*tw)
            break
    if chosen is None:raise ValueError('Measured full schedule exceeds reviewed/live finite allocation budget; never clamp')
    seconds=max(5000000/128000*(tv-validation['metric_seconds']),50*finite['processing_seconds'])
    seconds+=50*(finite['write_seconds']+finite['read_seconds'])+io['weights_load_seconds']+metric_seconds+cold+audit_seconds
    seconds=1.3*seconds+max(900,tr)
    hours=math.ceil(seconds/3600)
    if hours>launch['max_evaluate_hours'] or hours*3600>limit:raise ValueError('Finite evaluation exceeds reviewed allocation; no timeout-as-completion')
    chosen.update(evaluate_hours=hours,evaluation_seconds=seconds,note='Measured full schedule including replay/I/O/margin; queue time excluded.')
    return chosen

def production_order(plan):
    minutes=plan['recommendation']['train_allocations_minutes']
    if not 1<=len(minutes)<=9 or any(type(x) is not int or x<1 for x in minutes):raise ValueError('Malformed finite chain')
    return (['train'] if len(minutes)==1 else [f'train_{i:03d}' for i in range(len(minutes))])+['complete','evaluate','report']
