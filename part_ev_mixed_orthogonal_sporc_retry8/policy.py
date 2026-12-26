"""Eight-day retry of the one recorded allocation which never started."""
import time
import math
from part_ev_mixed_orthogonal_sporc_allocation import policy as H
from part_ev_mixed_orthogonal_sporc_allocation.policy import (
    PACKAGE,TIMEZONE,FIRST_DEADLINE,FIRST_DEADLINE_EPOCH,MAINTENANCE_START,
    MAINTENANCE_END,MAINTENANCE_END_EPOCH,RESERVATION,digest,remaining,
    resume_window,worker_deadline)

VERSION='mixed_sporc_never_started_retry_8d_20270104_deadline_v1'
DIRECTORY='manual_allocation_retry8'
FIRST_MINUTES=11520
FIRST_WALLTIME='8-00:00:00'
LATEST_START_EPOCH=FIRST_DEADLINE_EPOCH-FIRST_MINUTES*60
OLD_JOBS=dict(train='22262951',complete='22262952',evaluate='22262953',report='22262954')
RETRY_PREFIX='resume_001'
ZERO=dict(step=0,validated_checks=0,train_batches_consumed=0,validation_batches_consumed=0)
POLICY=dict(H.POLICY,version=VERSION,first_training_minutes=FIRST_MINUTES,
    first_latest_start_epoch=LATEST_START_EPOCH,
    pending_deadline='Slurm_cancel_if_full_eight_days_cannot_finish_before_cutoff_no_time_min',
    retry='same_admitted_candidate_first_start_only_after_exact_old_DEADLINE_StartNone_Elapsed0_no_allocations_no_progress',
    historical_jobs=OLD_JOBS,retry_journal=RETRY_PREFIX,
    historical_controller='unchanged_manual_allocation_snapshot_and_authority',
    no_progress='production_contains_only_original_campaign_and_optional_empty_lock',
    automatic_replacement=False)
POLICY_SHA256=digest(POLICY)


def require_policy():
    if digest(POLICY)!=POLICY_SHA256:raise ValueError('Frozen eight-day retry policy changed')


def wall_time():return time.time()


def initial_window(now=None):
    now=wall_time() if now is None else now
    if not math.isfinite(now) or now>LATEST_START_EPOCH:
        raise ValueError('The full eight-day allocation must start by 2026-12-27 08:00 America/New_York; January 4 cutoff unchanged')
