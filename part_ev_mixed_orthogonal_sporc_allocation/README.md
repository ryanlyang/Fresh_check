# Mixed orthogonal: nine-day first allocation, then reviewed manual recovery

Authorized on December 25, 2026 for the admitted two-A100 mixed-orthogonal
candidate. This separate operational controller reuses
`mixed_s101_geometry_mass_v2`: prepare **22261857**, benchmark **22261858**,
summary **22261859**, and the supplied successful independent admission review.
It requests **12,960 minutes (`9-00:00:00`)** for the first training allocation.
The original full recommendation remains **26,206 minutes**, including its
1.30 safety margin. The architecture, precision, fresh seed 101, Ranger/LR,
global batch 512, 1,000,000 attempted updates and 50 validations remain unchanged.
No benchmark is rerun and no additional control training is launched.

## Maintenance boundary

The supplied reservation begins January 5, 2027 at 08:00 and ends at 20:00.
The first training job has `--deadline=2027-01-04T08:00:00`, leaving a day before
maintenance. Slurm client processes use `TZ=America/New_York` for this date;
that is a per-process setting, not a change to the installed RC environment.
Before the first submission the controller reads live reservation `jchits_118`
in that timezone and requires both supplied start/end timestamps to match.
A missing, shifted or differently interpreted reservation blocks submission.
The fixed UTC cutoff is January 4 at 13:00 UTC. A worker guard independently
caps the engine deadline at that cutoff minus the original checkpoint reserve.

A full nine-day allocation must start by **December 26 at 08:00 New York time**.
Submitting before that time cannot guarantee it will start in time. As documented
in the [Slurm sbatch manual](https://slurm.schedmd.com/sbatch.html#OPT_deadline),
the scheduler removes a job that cannot finish within its deadline. There is no
`--time-min`, implicit request reduction, automatic move past maintenance or
automatic replacement training. The controller rejects a new first submission
after the latest-start boundary. Its worker guard also protects against an
unexpectedly late start. Original live Slurm preflight still decides feasibility.

If the scheduler cancels the job before it runs, there is **no progress to
resume**. A new post-maintenance first-start policy would need explicit review;
do not use a fresh candidate output or bypass a missing restart. If training
does run, the full-state continuation described below preserves that progress.

## Admission, checkpointing and continuation

The original dependency-complete candidate snapshot and all raw evidence remain
untouched. A separately committed/frozen controller lives in `manual_allocation`
under the admitted output. Its authority binds the candidate source, original
launch/benchmark/full production recommendation, new source and allocation
policy. Every start/resume reconstructs original raw admission. Each worker
also invokes the original worker's independent raw review before engine entry.
Historical allocations are authenticated against their own exact request,
including the first deadline; recovery does not reinterpret their durations.

The unchanged engine checkpoints every 1,000 attempts, around transactional
validation and on a coordinated stop/deadline. State includes model/buffers,
Ranger/RAdam moments, Lookahead slow weights/counter, both rank scalers/RNG,
private loader generators, stream/shard/cursor and trimmer state. Two generations
and the existing storage budgets remain. Recovery replays loaders without model
forwards or optimizer steps and restores RNG afterward. Immediate restoration is
exact; later trajectories retain their existing declared numerical bounds.

The original shutdown reserve is at least 900 seconds. A controlled incomplete
stop saves full state and returns **75**; Slurm may show `FAILED (75:0)` despite
the saved progress. The controller authenticates the current job's stop record
and complete checkpoint before recognizing this as a checkpointed pause.
Unexpected hard kills can lose an uncommitted tail; existing continuation
bookkeeping reports that limitation rather than inventing exact lost exposure.

The initial chain is train -> full-completion check -> evaluate -> report. The
completion stage runs after any training exit. An incomplete run fails that
gate, blocks evaluation/reporting and queues **no more training** automatically.
After maintenance ends on January 5 at 20:00, reviewed manual resume audits the
full state/history, requires all old chain jobs terminal and queues the same
experiment's remaining work. It requests measured remaining updates/checks,
replay, startup and I/O with the original margin/reserve, without a nine-day
recovery cap. Live limits may reject the request; nothing is silently clamped.
The original eight-resume bound remains. The old full production plan is never
rewritten to pretend nine days is sufficient for the entire experiment.

Unknown acknowledgements, partial chains, source changes, failed numerical
health and invalid checkpoints block blind retries. Explicit reconciliation
and missing-tail repair preserve one training root. A separate final allocation
report binds the unchanged scientific report to the operational ledger.

## Commands on sporcsubmit

Synchronize the committed controller files first. Do not edit the admitted
snapshot, launch, summary or benchmark. These commands reuse its successful
benchmark and queue **production**, not another benchmark:

```bash
cd /home/ryreu/atlas/Fresh_check
MIXED_RUN="$PWD/checkpoints/part_ev_mixed_orthogonal_sporc/mixed_s101_geometry_mass_v2"

# Read-only preview: nine days, Jan 4 deadline, original full recommendation.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc_allocation.sh --mode plan --output "$MIXED_RUN"

# One initial candidate training chain; no automatic second training job.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc_allocation.sh --mode start --reviewed --output "$MIXED_RUN"

bash sbatch/submit_part_ev_mixed_orthogonal_sporc_allocation.sh --mode status --output "$MIXED_RUN"
bash sbatch/submit_part_ev_mixed_orthogonal_sporc_allocation.sh --mode review --output "$MIXED_RUN"

# After Jan 5, 20:00 and all old jobs terminal: resume existing saved progress.
bash sbatch/submit_part_ev_mixed_orthogonal_sporc_allocation.sh --mode resume --reviewed --output "$MIXED_RUN"
```

For an unknown acknowledgement inspect ownership and the durable intent, then
use `--mode reconcile --reviewed --journal production --phase train --job ID`.
Later journals use `resume_001`, etc. For a known partial chain use
`--mode repair --reviewed --journal production`; it submits only the missing
tail. `--use-previous` applies only to an explicitly reviewed resume and audits
the older generation before publishing its pointer. Do not repeat an initial
submission under a different output to recover existing work.

No job was submitted during implementation. Actual storage, account/QoS,
deadline scheduling, two-A100 TERM/checkpoint handling, long native-loader
replay and eventual completion/evaluation remain remote checks. The successful
original benchmark qualifies the candidate; it does not prove this launcher's
operation or any classification gain.

## Local verification

**32 tests passed** under Python 3.14.3 / Torch 2.12.1+cpu: the 30-case
controller/source/engine suite (50.62 seconds), followed by two invalid-deadline
checks. They cover exact nine-day requests and the first deadline, timezone
scoping, live-reservation mismatch rejection, late-submission rejection,
maintenance-end resume eligibility, immutable full scientific plans, per-job
historical requests, original Slurm command/GPU authentication, duplicate and
unknown acknowledgements, missing-tail repair, measured recovery requests,
explicit previous-generation binding, full checkpointed-stop audits and the
unchanged incomplete-training completion gate.

Real Git/archive tests checked complete committed dependencies, corruption,
missing/dirty files, cold operation using both independent snapshots and
read-only planning. Both Bash wrappers have LF newlines and passed syntax checks.
The scoped hooks restore the functions present on entry after success or failure;
the deadline guard never extends an earlier allocation deadline and rejects NaN.

The two-process Gloo test used the actual mixed model and native training engine
with synthetic loaders. It checkpointed after five attempts, resumed to 14 and
matched an uninterrupted 14-attempt run. One injected coordinated AMP overflow
left 13 successful updates and one skipped attempt. Both ranks' serialized RNG,
scalers, modes, private generators and stream witnesses matched exactly;
model/optimizer trajectories met the existing bounded comparisons. The original
resume audit passed and no training-complete marker or evaluation eligibility
was created. This tests CPU continuation, not A100 execution or long ROOT replay.

The original mixed engine, shared execution code, sparse controller and existing
campaigns were not edited. The only candidate-package change is a README link
to this separately frozen allocation policy. Actual remote checks listed above
remain required; no submitted job or measured classification improvement is claimed.
