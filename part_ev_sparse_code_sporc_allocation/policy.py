"""Allocation duration is independent of the unchanged scientific training budget."""
import hashlib
import json
import math

VERSION='sparse_sporc_first_11d12h_manual_resume_v1'
FIRST_MINUTES=16560
PACKAGE='part_ev_sparse_code_sporc'
DIRECTORY='manual_allocation'
POLICY=dict(version=VERSION,first_training_minutes=FIRST_MINUTES,
    resumes='explicit_review_only_measured_remaining_work_plus_replay_and_margin',
    automatic_next_training=False,attempts=1000000,validation_checks=50,
    candidate_source='original_admitted_frozen_snapshot_unchanged',
    checkpoint='original_complete_two_rank_Ranger_scaler_RNG_stream_transaction',
    incomplete_exit=75,evaluation='original_full_completion_gate',
    full_cost='original_benchmark_recommendation_retained_without_clamping',
    max_resumes=8)


def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


POLICY_SHA256=digest(POLICY)


def require_policy():
    if digest(POLICY)!=POLICY_SHA256:raise ValueError('Frozen manual-allocation policy changed')


def remaining(recommendation,state):
    """Same remaining-work terms as the admitted recovery projection, uncapped."""
    r=recommendation;attempt=state['step'];committed=state['validated_checks']
    if (type(attempt) is not int or not 0<=attempt<=1000000 or type(committed) is not int
        or not 0<=committed<=min(50,attempt//20000)
        or state['train_batches_consumed']!=attempt or state['validation_batches_consumed']!=committed*2500):
        raise ValueError('Invalid canonical recovery work/check/cursor position')
    checks=50-committed
    replay=state['train_batches_consumed']*r['replay_train_seconds_per_batch']+state['validation_batches_consumed']*r['replay_val_seconds_per_batch']
    writes=1000-attempt//1000+2*checks+6
    seconds=1.3*((1000000-attempt)*r['seconds_per_attempt']+10*checks*r['validation_128k_seconds']+
        writes*r['restart_write_seconds']+(checks+1)*r['weights_write_seconds']+
        r['cold_start_seconds']+r['admission_audit_seconds']+replay)+r['shutdown_margin_seconds']
    if not math.isfinite(seconds) or seconds<=0 or r['margin']!=1.3:raise ValueError('Invalid measured recovery projection')
    minutes=math.ceil(seconds/60)
    return dict(remaining_attempts=1000000-attempt,remaining_checks=checks,
        projected_replay_seconds=replay,required_minutes=minutes,requested_minutes=minutes)
