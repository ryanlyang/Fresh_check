"""Finite measured-cost allocation planning; scientific budget is never shortened."""
import math
from .config import POLICY


def initial_limit(launch):
    first=launch.get('first_allocation_hours');pause=launch.get('pause_after_first_allocation',False)
    if first is None and pause is False:return None
    if (type(first) is not int or not 1<=first<=min(launch.get('allocation_limit_hours',0),launch.get('max_train_hours',480))
            or pause is not True):
        raise ValueError('First allocation requires a separate bounded ceiling and an explicit reviewed-resume pause')
    return first


def recommend(timing,validation,io,cold,replay,metric_seconds,finite,launch,*,audit_seconds):
    allocation=launch.get('allocation_limit_hours',launch['max_train_hours'])
    if (type(allocation) is not int or not 1<=allocation<=POLICY['max_allocation_hours']
            or type(launch['max_train_hours']) is not int or not 1<=launch['max_train_hours']<=POLICY['max_train_hours']):
        raise ValueError('Frozen continuation ceilings: at most 480 hours per allocation and 960 hours total')
    single=launch.get('single_training_allocation',False)
    if type(single) is not bool:raise ValueError('Single-training-allocation policy must be boolean')
    first=initial_limit(launch)
    tau=max(max(w['seconds']/w['steps'] for w in timing['training']['windows']),
            timing['stress']['seconds']/timing['stress']['measured_steps']+replay['train_seconds_per_batch'])
    tv=validation['seconds'];tr=io['restart_seconds'];tw=io['weights_seconds']
    limit=allocation*3600;chosen=None
    def candidates():
        for segments in range(1,2 if single else POLICY['max_resumes']+2):
            if first is None or segments==1:
                yield [math.ceil(i*1000000/segments) for i in range(segments+1)]
            else:
                # Prefer the largest completed-check prefix fitting the first
                # ceiling, then divide the rest across bounded later jobs.
                for prefix in range(980000,0,-20000):
                    yield [0]+[prefix+math.ceil(i*(1000000-prefix)/(segments-1)) for i in range(segments)]
    for boundaries in candidates():
        segments=len(boundaries)-1
        replay_seconds=[];allocations=[]
        required=[]
        for index,(start,stop) in enumerate(zip(boundaries,boundaries[1:])):
            replay_cost=start*replay['train_seconds_per_batch']+(start//20000*2500)*replay['val_seconds_per_batch']
            replay_seconds.append(replay_cost)
            checks=stop//20000-start//20000
            writes=math.ceil((stop-start)/1000)+2*checks+5
            # One interrupted check per boundary is conservatively re-executed;
            # it never becomes additional committed scientific exposure.
            work=(stop-start)*tau+(checks+int(start>0))*10*tv+writes*tr+(checks+1)*tw+cold+audit_seconds+replay_cost
            seconds=1.30*work+max(900,tr)
            required.append(math.ceil(seconds/60))
            allocations.append(first*60 if first is not None and index==0 else required[-1])
        m=segments-1
        total=1.30*(1000000*tau+(500+10*m)*tv+(1105+3*m)*tr+51*tw+segments*(cold+audit_seconds)+sum(replay_seconds))
        manual=0.
        if first is not None and boundaries[1]<1000000:
            # Reviewed resume retains the old phase order. It may first run an
            # authenticated completed-prefix no-op, or recover a shorter first
            # segment after interruption. Budget its worst prefix replay and
            # cold qualification instead of treating that allocation as free.
            manual=1.30*(cold+audit_seconds+replay_seconds[1]+10*tv+5*tr+tw)+max(900,tr)
        reserved=sum(allocations)*60+math.ceil(manual/60)*60
        fits_first=first is None or required[0]<=first*60
        if fits_first and max(allocations)*60<=limit and total+manual<=launch['max_train_hours']*3600 and reserved<=launch['max_train_hours']*3600:
            chosen=dict(train_hours=math.ceil((total+manual)/3600),train_seconds=total+manual,train_allocations_minutes=allocations,
                continuation_attempt_boundaries=boundaries,replay_seconds=replay_seconds,segments=segments,
                seconds_per_attempt=tau,margin=1.30,cold_start_seconds=cold,
                shutdown_margin_seconds=max(900,tr),
                validation_seconds=500*tv,interrupted_validation_allowance_seconds=10*m*tv,
                validation_commit_seconds=1.30*(10*tv+tr+tw),
                admission_audit_seconds=audit_seconds,write_seconds=(1105+3*m)*tr+51*tw)
            if first is not None:
                chosen.update(first_allocation_hours=first,pause_after_first_allocation=True,
                    manual_pause_allowance_seconds=manual,projected_reserved_training_minutes=math.ceil(reserved/60))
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
    return chosen

def production_order(plan):
    allocations=plan['recommendation'].get('train_allocations_minutes')
    if allocations is None:return ['train','complete','evaluate','report']
    if not 1<=len(allocations)<=9 or any(type(x) is not int or x<=0 for x in allocations):
        raise ValueError('Invalid finite continuation schedule')
    train=['train'] if len(allocations)==1 else [f'train_{i:03d}' for i in range(len(allocations))]
    return train+['complete','evaluate','report']


def dispatch_order(plan,launch):
    """The maintenance profile deliberately leaves its later chain unsubmitted."""
    full=production_order(plan);first=initial_limit(launch);rec=plan['recommendation']
    if first is None:
        if rec.get('pause_after_first_allocation',False):raise ValueError('Undeclared initial production pause')
        return full
    if (rec.get('first_allocation_hours')!=first or rec.get('pause_after_first_allocation') is not True
            or rec['train_allocations_minutes'][0]!=first*60):
        raise ValueError('First-allocation request differs from its reconstructed admission')
    return full[:1]
