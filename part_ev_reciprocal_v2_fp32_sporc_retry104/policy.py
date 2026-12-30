"""104-hour first-start retry; finish deadline equals actual maintenance start."""
import time
import math
from datetime import datetime,timezone
from part_ev_reciprocal_v2_fp32_sporc_allocation import policy as H
from part_ev_reciprocal_v2_fp32_sporc_allocation.policy import (
    PACKAGE,TIMEZONE,MAINTENANCE_START,MAINTENANCE_END,MAINTENANCE_END_EPOCH,
    RESERVATION,digest,remaining,resume_window)

VERSION='reciprocal_fp32_never_started_retry_104h_maintenance_start_v1'
DIRECTORY='manual_allocation_retry104'
FIRST_MINUTES=6240
FIRST_WALLTIME='4-08:00:00'
FIRST_DEADLINE=MAINTENANCE_START
FIRST_DEADLINE_EPOCH=int(datetime(2027,1,5,13,tzinfo=timezone.utc).timestamp())
LATEST_START_EPOCH=FIRST_DEADLINE_EPOCH-FIRST_MINUTES*60
LATEST_FIRST_START='2027-01-01T00:00:00'
OLD_JOBS=dict(train='22276766',complete='22276767',evaluate='22276768',report='22276769')
RETRY_PREFIX='resume_001'
ZERO=dict(step=0,validated_checks=0,train_batches_consumed=0,validation_batches_consumed=0)
POLICY=dict(H.POLICY,version=VERSION,first_training_minutes=FIRST_MINUTES,
    first_training_deadline=FIRST_DEADLINE,first_training_deadline_epoch=FIRST_DEADLINE_EPOCH,
    first_latest_start_epoch=LATEST_START_EPOCH,
    pending_deadline='Slurm_cancel_if_full_104_hours_cannot_finish_by_actual_maintenance_start_no_time_min',
    retry='same_admitted_candidate_first_start_only_after_exact_old_DEADLINE_StartNone_Elapsed0_no_allocations_no_progress',
    historical_jobs=OLD_JOBS,retry_journal=RETRY_PREFIX,
    historical_controller='unchanged_manual_allocation_114h_snapshot_and_authority',
    no_progress='production_contains_only_original_campaign_and_optional_empty_lock',
    automatic_replacement=False)
POLICY_SHA256=digest(POLICY)


def require_policy():
    H.require_policy()
    constants=dict(version=VERSION,first_training_minutes=FIRST_MINUTES,
        first_training_deadline=FIRST_DEADLINE,first_training_deadline_epoch=FIRST_DEADLINE_EPOCH,
        first_latest_start_epoch=LATEST_START_EPOCH,historical_jobs=OLD_JOBS,retry_journal=RETRY_PREFIX)
    if digest(POLICY)!=POLICY_SHA256 or any(POLICY[k]!=v for k,v in constants.items()):
        raise ValueError('Frozen 104-hour retry policy changed')


def wall_time():return time.time()


def initial_window(now=None):
    now=wall_time() if now is None else now
    if not math.isfinite(now) or now>LATEST_START_EPOCH:
        raise ValueError('The full 104-hour allocation must start by 2027-01-01 00:00 America/New_York to finish by actual January 5 08:00 maintenance start')


def worker_deadline(current,margin,*,wall=None,monotonic=None):
    """Preserve the original save/shutdown reserve before actual maintenance starts."""
    wall=wall_time() if wall is None else wall
    monotonic=time.monotonic() if monotonic is None else monotonic
    if (not all(math.isfinite(v) for v in (wall,monotonic,margin)) or margin<900
        or not (math.isfinite(current) or current==math.inf)):
        raise ValueError('Actual clock and original checkpoint reserve required')
    return min(current,monotonic+max(0,FIRST_DEADLINE_EPOCH-wall-margin))
