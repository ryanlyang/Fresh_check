"""One benchmark-sized allocation; infeasibility never silently splits training."""
import math

def recommend(timing,validation,io,cold,replay,metric_seconds,finite,launch,*,audit_seconds):
    tau=max(max(w['seconds']/w['steps'] for w in timing['training']['windows']),
            timing['stress']['seconds']/timing['stress']['measured_steps']+replay['train_seconds_per_batch'])
    tv,tr,tw=validation['seconds'],io['restart_seconds'],io['weights_seconds']
    # A selected validation commit can write weights followed by the complete
    # restart. Both timed paths fsync their payload/directory; reserve both.
    reserve=max(900,tr+tw)
    # m=0 of the frozen full-work accounting; a single initial allocation.
    seconds=1.3*(1e6*tau+500*tv+1120*tr+51*tw+cold+audit_seconds)
    minutes=math.ceil((seconds+reserve)/60)
    live=launch.get('allocation_limit_hours');budget=launch.get('max_train_hours')
    if live is not None and minutes>live*60:raise ValueError(f'Measured production requires {minutes} minutes in one allocation; live limit {live*60:g}; no clamping or automatic splitting')
    if budget is not None and minutes>budget*60:raise ValueError('Measured production exceeds explicit reviewed resource ceiling')
    eval_seconds=max(5000000/128000*(tv-validation['metric_seconds']),50*finite['processing_seconds'])
    eval_seconds+=50*(finite['write_seconds']+finite['read_seconds'])+io['weights_load_seconds']+metric_seconds+cold+audit_seconds
    eval_seconds=1.3*eval_seconds+reserve;eval_minutes=math.ceil(eval_seconds/60)
    if live is not None and eval_minutes>live*60:raise ValueError('Measured evaluation exceeds live single-allocation limit')
    if launch.get('max_evaluate_hours') is not None and eval_minutes>60*launch['max_evaluate_hours']:raise ValueError('Measured evaluation exceeds explicit reviewed ceiling')
    return dict(train_hours=math.ceil(minutes/60),train_seconds=seconds,requested_train_seconds=minutes*60,
      train_allocations_minutes=[minutes],continuation_attempt_boundaries=[0,1000000],segments=1,
      seconds_per_attempt=tau,margin=1.3,cold_start_seconds=cold,shutdown_margin_seconds=reserve,
      validation_seconds=500*tv,interrupted_validation_allowance_seconds=0,admission_audit_seconds=audit_seconds,
      validation_128k_seconds=tv,restart_write_seconds=tr,weights_write_seconds=tw,
      replay_train_seconds_per_batch=replay['train_seconds_per_batch'],replay_val_seconds_per_batch=replay['val_seconds_per_batch'],
      write_seconds=1120*tr+51*tw,replay_seconds=[0.],evaluate_hours=math.ceil(eval_minutes/60),
      evaluate_minutes=eval_minutes,evaluation_seconds=eval_seconds,
      note='Full measured single allocation with safety margin. Unexpected interruption requires reviewed complete-state recovery.')

def recovery_feasibility(plan,state):
    """Reviewed resume must budget remaining work AND actual-cursor replay."""
    r=plan['recommendation'];attempt=state['step'];checks=50-state['validated_checks']
    if not 0<=attempt<=1000000 or not 0<=checks<=50:raise ValueError('Invalid recovery work position')
    replay=state['train_batches_consumed']*r['replay_train_seconds_per_batch']+state['validation_batches_consumed']*r['replay_val_seconds_per_batch']
    writes=1000-attempt//1000+2*checks+6
    seconds=1.3*((1000000-attempt)*r['seconds_per_attempt']+10*checks*r['validation_128k_seconds']+
      writes*r['restart_write_seconds']+(checks+1)*r['weights_write_seconds']+
      r['cold_start_seconds']+r['admission_audit_seconds']+replay)+r['shutdown_margin_seconds']
    required=math.ceil(seconds/60);frozen=r['train_allocations_minutes'][0]
    if required>frozen:raise ValueError(f'Reviewed recovery needs {required} minutes including replay; frozen single allocation is {frozen}; no clamping/reset/silent extension')
    return dict(remaining_attempts=1000000-attempt,remaining_checks=checks,projected_replay_seconds=replay,
                required_minutes=required,requested_minutes=frozen)

def production_order(plan):
    r=plan['recommendation'];minutes=r['train_allocations_minutes']
    if (r['segments']!=1 or len(minutes)!=1 or type(minutes[0]) is not int or minutes[0]<1
            or r['continuation_attempt_boundaries']!=[0,1000000]):raise ValueError('Only one complete measured production allocation is authorized')
    return ['train','complete','evaluate','report']
