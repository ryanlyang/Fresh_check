"""Replace one exact unstarted five-day chain with four days eight hours."""
import math
import time
from part_ev_reciprocal_v2_fp32_sporc_retry5d import policy as H
from part_ev_reciprocal_v2_fp32_sporc_retry5d.policy import (
    PACKAGE,TIMEZONE,MAINTENANCE_START,MAINTENANCE_END,MAINTENANCE_END_EPOCH,
    RESERVATION,FIRST_DEADLINE,FIRST_DEADLINE_EPOCH,digest,remaining,
    resume_window,worker_deadline)

VERSION='reciprocal_fp32_replace_unstarted_5d_with_104h_maintenance_start_v1'
DIRECTORY='manual_allocation_retry4d8'
FIRST_MINUTES=6240
FIRST_WALLTIME='4-08:00:00'
LATEST_START_EPOCH=FIRST_DEADLINE_EPOCH-FIRST_MINUTES*60
LATEST_FIRST_START='2027-01-01T00:00:00'
OLD_JOBS=dict(train='22277046',complete='22277047',evaluate='22277048',report='22277049')
PREVIOUS_PREFIX='resume_001'
RETRY_PREFIX='resume_002'
POLICY=dict(H.POLICY,version=VERSION,first_training_minutes=FIRST_MINUTES,
    first_latest_start_epoch=LATEST_START_EPOCH,
    pending_deadline='full_104_hours_must_fit_by_actual_maintenance_start_no_time_min',
    replacement_jobs=OLD_JOBS,previous_journal=PREVIOUS_PREFIX,retry_journal=RETRY_PREFIX,
    historical_controller='unchanged_five_day_and_114_hour_snapshots_and_authorities',
    cancellation='exact_owned_PENDING_Runtime0_Restarts0_hold_recheck_cancel_pending_confirm_terminal_no_progress',
    retry='explicit_null_checkpoint_first_start_only_after_previous_train_CANCELLED_or_DEADLINE_StartNone_Elapsed0_AllocTRES_empty',
    automatic_replacement=False)
POLICY_SHA256=digest(POLICY)


def require_policy():
    H.require_policy()
    constants=dict(version=VERSION,first_training_minutes=FIRST_MINUTES,
        first_latest_start_epoch=LATEST_START_EPOCH,replacement_jobs=OLD_JOBS,
        previous_journal=PREVIOUS_PREFIX,retry_journal=RETRY_PREFIX,
        first_training_deadline=FIRST_DEADLINE,first_training_deadline_epoch=FIRST_DEADLINE_EPOCH)
    if digest(POLICY)!=POLICY_SHA256 or any(POLICY[k]!=v for k,v in constants.items()):
        raise ValueError('Frozen four-day eight-hour replacement policy changed')


def wall_time():return time.time()


def initial_window(now=None):
    now=wall_time() if now is None else now
    if not math.isfinite(now) or now>LATEST_START_EPOCH:
        raise ValueError('The full 104-hour replacement must start by 2027-01-01 00:00 America/New_York to finish by actual January 5 08:00 maintenance start')
