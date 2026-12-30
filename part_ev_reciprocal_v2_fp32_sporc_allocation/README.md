# Reciprocal v2 FP32: four-day eight-hour initial training allocation

Authorized December 30, 2026 following the successful independent review of
`reciprocal_v2_fp32_s101_v4`: prepare **22273043**, benchmark **22273044**,
summary **22273045**. Reuse that admitted output and its frozen candidate;
do not run another benchmark or create another candidate output.

The revised first training allocation requests **6,240 minutes (`4-08:00:00`)**, on
two A100s with eight CPUs and 128 GiB host memory. The full measured training
recommendation remains **13,240 minutes**, including its original 1.30 margin.
This adapter changes the initial allocation duration and its maintenance
boundary. All original raw admission gates, model/precision identity, seed 101,
Ranger/Lookahead/LR, batch 512, 1M attempted updates and 50 validations remain.

## Maintenance and scheduling

The user-supplied reservation `jchits_118` starts **January 5, 2027 at 08:00**
and ends **20:00**, America/New_York. The controller reads the live reservation
in that timezone and requires its start/end to match before submitting.
Its initial training request includes `--deadline=2027-01-04T08:00:00`,
leaving one calendar day before maintenance. The 104-hour job must start by
**December 31 at 00:00**. At December 30 at 16:00, this leaves eight hours
for queueing; an immediate start would finish January 4 at midnight, leaving
32 hours before maintenance. The user authorized the reduction from the
earlier five-day request after missing its start window.

[Slurm's deadline option](https://slurm.schedmd.com/sbatch.html#OPT_deadline)
can remove a pending job if its full requested runtime no longer fits. No
`--time-min` or automatic reduction is used. The controller rejects a new
initial submission after the latest-start boundary; a worker guard independently
caps work at the absolute cutoff minus the existing checkpoint reserve. Child
processes use `TZ=America/New_York`; the installed RC environment is unchanged.
If the job never starts, it has no checkpoint to resume. A post-maintenance
first start needs a separately reviewed policy, rather than bypassing a missing
restart or relabeling a fresh run as continuation.

## Checkpoint and recovery behavior

The revised controller is frozen under `manual_allocation_104h` within
the admitted v4 output. Its hashed authority binds both source snapshots, the
original launch/benchmark and unchanged full recommendation. Every start/resume
reconstructs the original raw admission; workers retain the independent raw
review and exact Slurm job/owner/resource/request authentication. The public
benchmark-only controller and the admitted source are unchanged.
Any earlier five-day controller under `manual_allocation` is left untouched.
An existing production submission journal blocks a new policy enrollment;
inspect/reconcile its jobs using the original controller instead of creating
a duplicate training root. The user's December 30 check reported no earlier
controller and no production submission journal.

The original engine saves complete state every 1,000 attempts, around committed
validation and on coordinated deadline/stop. This includes model/buffers,
Ranger moments and Lookahead state, both ranks' scalers/RNG, trimmer state,
private loader generators and stream witnesses/cursors. Two retained generations
and all storage limits remain. Recovery replays loaders without model forwards
or optimizer updates, then restores RNG. A controlled incomplete stop returns
**75** after saving state; Slurm may show `FAILED (75:0)`. The stop checker
requires the current job's authenticated stop record and valid full checkpoint.
Hard termination can lose an uncommitted tail; it is not an exact continuation
from an unsaved instant.

The chain is train -> full-completion check -> evaluate -> report. An incomplete
run fails the completion gate, blocks evaluation/reporting, and queues no
additional training automatically. After **January 5 at 20:00**, and after all
old chain jobs are terminal, reviewed manual resume audits saved state/history
and requests the measured remaining work, replay, startup and I/O with the
original margin/reserve. Live limits can reject the duration; it is never
silently shortened. At most eight reviewed resumes remain available. The
unchanged engine restores progress from the same experiment.

## Commands on sporcsubmit

Push the committed adapter locally, then pull it on SPORC. These commands
schedule production using the completed v4 benchmark:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
RECIP_FP32="$PWD/checkpoints/part_ev_reciprocal_v2_fp32_sporc/reciprocal_v2_fp32_s101_v4"

bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_allocation.sh \
  --mode plan --output "$RECIP_FP32"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_allocation.sh \
  --mode start --reviewed --output "$RECIP_FP32"

bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_allocation.sh \
  --mode status --output "$RECIP_FP32"

# After maintenance, if training is incomplete and all old jobs are terminal:
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc_allocation.sh \
  --mode resume --reviewed --output "$RECIP_FP32"
```

Unknown acknowledgements block duplicate submission. Use reviewed `reconcile`
with `--journal production --phase train --job ID` to authenticate a missing
acknowledgement, or `repair --journal production` for a known missing chain tail.
Later journals are `resume_001`, etc. Explicit `--use-previous` is only for
reviewed resume after auditing the older checkpoint generation.

Local tests submit no jobs and open no JetClass events. Actual Slurm admission,
queue/start deadline, two-A100 shutdown, long ROOT replay and eventual training
completion remain remote checks. A benchmark pass establishes eligibility;
it does not establish classification improvement.

## Local verification

The revised 104-hour controller passed **34 tests** on Python 3.14.3 / CPU
Torch 2.12.1 in 59.53 seconds. The initial five-day version had passed 32 tests.
The revised checks include the December 30 at 16:00 start/32-hour maintenance
buffer calculation, rejection of prior production journals before bootstrap,
and preservation of an earlier five-day source snapshot. They also cover exact
104-hour/deadline/TERM requests, scoped New York timezone,
live-maintenance mismatch and late-start rejection, post-maintenance resume,
immutable full scientific plans, checkpoint-bound historical requests,
unknown-acknowledgement and duplicate guards, missing-tail repair, original
Slurm owner/resources/command authentication, measured remaining-work/replay
requests and the unchanged full-completion gate. Real Git/archive tests retain
both separate source snapshots, reject dirty/missing/corrupt dependencies and
exercise cold read-only planning. Both Bash wrappers pass syntax/LF checks;
all ten new Python files parse under Python 3.10 grammar.

The real two-process Gloo test uses the actual reciprocal FP32 candidate and
native engine with synthetic loaders. It checkpoints after five attempts,
resumes to 14 and compares with an uninterrupted 14-attempt run. An injected
coordinated AMP overflow leaves 13 successful updates and one skip. Model and
Ranger state meet the existing bounded comparisons; both rank RNG/scaler,
mode, private-generator and stream state match exactly. The original resume
audit passes, and the incomplete run creates no training-complete marker.
This verifies CPU continuation, not full-batch A100 or long ROOT replay.
