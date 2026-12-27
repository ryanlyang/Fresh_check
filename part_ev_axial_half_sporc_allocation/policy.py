"""Explicit partial allocations; the complete scientific cost is never shortened."""
import hashlib
import json
import math
from datetime import datetime,timezone
import time

VERSION='axial_half_first_7d_20270104_deadline_resume_max20d_v1'
PACKAGE='part_ev_measurement_axial_half_sporc'
DIRECTORY='manual_allocation'
FIRST_MINUTES=7*24*60
FIRST_WALLTIME='7-00:00:00'
RESUME_MAX_MINUTES=20*24*60
TIMEZONE='America/New_York'
FIRST_DEADLINE='2027-01-04T08:00:00'
LATEST_FIRST_START='2026-12-28T08:00:00'
MAINTENANCE_START='2027-01-05T08:00:00'
MAINTENANCE_END='2027-01-05T20:00:00'
RESERVATION='jchits_118'
FIRST_DEADLINE_EPOCH=int(datetime(2027,1,4,13,tzinfo=timezone.utc).timestamp())
LATEST_START_EPOCH=FIRST_DEADLINE_EPOCH-FIRST_MINUTES*60
MAINTENANCE_END_EPOCH=int(datetime(2027,1,6,1,tzinfo=timezone.utc).timestamp())
POLICY=dict(version=VERSION,first_training_minutes=FIRST_MINUTES,
    resume_max_minutes=RESUME_MAX_MINUTES,first_training_deadline=FIRST_DEADLINE,timezone=TIMEZONE,
    first_training_deadline_epoch=FIRST_DEADLINE_EPOCH,first_latest_start_epoch=LATEST_START_EPOCH,
    maintenance_start=MAINTENANCE_START,maintenance_end=MAINTENANCE_END,reservation=RESERVATION,
    pending_deadline='full_seven_days_must_fit_before_cutoff_no_time_min',
    worker_deadline='actual_allocation_end_or_absolute_cutoff_minus_original_reserve',
    resumes='reviewed_measured_remaining_work_and_replay_then_up_to_twenty_day_partial_allocation',
    automatic_next_training=False,attempts=1000000,validation_checks=50,max_resumes=8,
    candidate_source='original_frozen_half_benchmark_unchanged',
    checkpoint='original_complete_two_rank_Ranger_scaler_RNG_stream_transaction',
    incomplete_exit=75,evaluation='original_full_completion_gate',
    full_cost='full_measured_work_plus_original_margin_retained_even_above_single_job_limit',
    admission_change='only_full_work_single_allocation_feasibility_replaced_by_explicit_per_job_authority')

def digest(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
POLICY_SHA256=digest(POLICY)
def require_policy():
    constants=dict(first_training_minutes=FIRST_MINUTES,resume_max_minutes=RESUME_MAX_MINUTES,
        first_training_deadline=FIRST_DEADLINE,timezone=TIMEZONE,
        first_training_deadline_epoch=FIRST_DEADLINE_EPOCH,first_latest_start_epoch=LATEST_START_EPOCH,
        maintenance_start=MAINTENANCE_START,maintenance_end=MAINTENANCE_END,reservation=RESERVATION)
    if digest(POLICY)!=POLICY_SHA256 or any(POLICY[k]!=v for k,v in constants.items()):
        raise ValueError('Frozen axial allocation policy changed')
def wall_time():return time.time()
def initial_window(now=None):
    now=wall_time() if now is None else now
    if not math.isfinite(now) or now>LATEST_START_EPOCH:
        raise ValueError('The full seven-day allocation must start by 2026-12-28 08:00 America/New_York; no silent shortening or shifted maintenance deadline')
def resume_window(now=None):
    now=wall_time() if now is None else now
    if not math.isfinite(now) or now<MAINTENANCE_END_EPOCH:
        raise ValueError('Reviewed continuation requires maintenance end: 2027-01-05 20:00 America/New_York')
def worker_deadline(current,margin,*,wall=None,monotonic=None):
    wall=wall_time() if wall is None else wall
    monotonic=time.monotonic() if monotonic is None else monotonic
    if (not all(math.isfinite(v) for v in (wall,monotonic,margin)) or margin<900
        or not (math.isfinite(current) or current==math.inf)):
        raise ValueError('Actual clock and original checkpoint reserve required')
    return min(current,monotonic+max(0,FIRST_DEADLINE_EPOCH-wall-margin))
def remaining(recommendation,state):
    require_policy();r=recommendation;attempt=state['step'];committed=state['validated_checks']
    if (type(attempt) is not int or not 0<=attempt<=1000000 or type(committed) is not int
        or not 0<=committed<=min(50,attempt//20000) or attempt//20000-committed>1
        or state['train_batches_consumed']!=attempt or state['validation_batches_consumed']!=committed*2500):
        raise ValueError('Invalid recovery work/validation/cursor position')
    checks=50-committed
    replay=attempt*r['replay_train_seconds_per_batch']+state['validation_batches_consumed']*r['replay_val_seconds_per_batch']
    writes=1000-attempt//1000+2*checks+6
    seconds=1.3*((1000000-attempt)*r['seconds_per_attempt']+10*checks*r['validation_128k_seconds']+
        writes*r['restart_write_seconds']+(checks+1)*r['weights_write_seconds']+
        r['cold_start_seconds']+r['admission_audit_seconds']+replay)+r['shutdown_margin_seconds']
    if not math.isfinite(seconds) or seconds<=0 or r['margin']!=1.3:raise ValueError('Invalid measured recovery projection')
    required=math.ceil(seconds/60);requested=min(required,RESUME_MAX_MINUTES)
    return dict(remaining_attempts=1000000-attempt,remaining_checks=checks,
        projected_replay_seconds=replay,required_minutes=required,requested_minutes=requested,
        partial_allocation=required>requested,requires_manual_continuation_if_incomplete=True)
