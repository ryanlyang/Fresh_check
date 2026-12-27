# Axial half: seven days first, then reviewed continuations of up to twenty days

Authorized on December 27, 2026. This additive operational controller reuses
the completed half-checkpoint two-A100 benchmark **22266443** and its immutable
source, packets, launch, campaign and failed summary **22266444**. The summary
reported one allocation-budget failure: **39,254 minutes** of full scientific
work versus a **28,800-minute** single-job limit. Its failed status remains.

The new admission policy reconstructs every original numerical, precision,
normalization, geometry/mass, restart, memory, loading, storage and timing gate,
then authenticates the actual completed prepare/benchmark allocations. It
prices the complete work with the original 1.30 margin without requiring its
sum to fit into a single allocation. Only that aggregate/per-job constraint
changes. The retained full cost is never shortened. Evaluation still must fit
its original live limit. Missing evidence, any other historical failure, a
changed source/summary, or changed owner/resources prevents production.

A new, separately hashed production authority records this allocation policy,
the full estimate and the historical failed summary hash. It authorizes only
reviewed bounded allocations. Source and enrollments live under
`manual_allocation` in the existing benchmark output; no original benchmark,
summary, source file, physics default or active campaign is rewritten. The
595 parameter tensors, half tile schedule, recipe, AMP/Ranger/LR, global512,
one million attempted updates and fifty validations remain unchanged. Fresh
production never loads benchmark weights or optimizer exposure.

## First allocation and maintenance

The first request is **10,080 minutes (`7-00:00:00`)** on two same-node A100s,
eight CPUs and 128 GiB host RAM, with the original checkpoint warning/reserve
of at least 900 seconds. Its absolute deadline is **January 4, 2027, 08:00
America/New_York**, leaving a day before the supplied January 5 maintenance.
Seven complete days require starting by **December 28 at 08:00** in that zone.
The controller checks the live `jchits_118` reservation before initial
submission, rejects a changed start/end, and scopes Slurm clients to that
timezone. The worker independently stops before the absolute cutoff.

Queue delays can prevent the full request from fitting before the deadline;
submission is not a promise of a start. No shorter `--time-min`, shifted
deadline or automatic post-maintenance initial start is used. If the initial
job never starts, there is no checkpoint to resume and a later first-start
policy needs review.

## Full state and later allocations

The original engine commits periodic/validation checkpoints and saves on a
coordinated deadline stop. It retains model/buffers, full Ranger/RAdam caches,
Lookahead, scaler, both ranks' RNG, private loader generators, stream/shard
cursors, trimming state and the exact half execution descriptor. Two restart
generations, selected weights and all storage limits remain. Raw loader replay
performs no optimization; RNG is restored afterward. LR and the attempted-update
clock continue from the checkpoint.

An incomplete clean stop may show `FAILED (75:0)` in Slurm. The stop checker
recognizes a pause only after authenticating the current job's stop record and
complete state, and rejects health or loader failures. The full-completion
stage runs after training exits and blocks evaluation/reporting until all work
is complete. It never queues another training job automatically.

After January 5 at 20:00 New York time, explicit reviewed resume requires all
old jobs terminal and independently validates the complete checkpoint/history.
It budgets remaining updates/validations, writes, startup and actual-cursor
replay with the original margin. A continuation requests the measured remaining
budget or **28,800 minutes (twenty days)**, whichever is smaller. Both required
and requested minutes are retained separately. A partial request never claims
to finish the experiment; further explicit continuations remain possible
within the original eight-resume bound. Actual live Slurm limits/preflight and
any explicit aggregate resource ceiling can reject a request. They are not
silently raised. Every historical job is audited against its own exact duration.

## Commands on SPORC

Push the committed controller locally and pull on SPORC first. Reuse the
completed benchmark output; do not queue another benchmark or create a second
training root. Plan is read-only. Reviewed start performs the full CPU raw
reconstruction before submitting and may take several minutes.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
AXIAL_HALF="$PWD/checkpoints/part_ev_measurement_axial_half_sporc/axial_half_s101_v1"

bash sbatch/submit_part_ev_axial_half_sporc_allocation.sh \
  --mode plan --output "$AXIAL_HALF"
bash sbatch/submit_part_ev_axial_half_sporc_allocation.sh \
  --mode start --reviewed --output "$AXIAL_HALF"
```

The first chain is train -> full-completion gate -> evaluate -> report.
Inspect the operational controller and, after maintenance and terminal jobs,
resume the same experiment:

```bash
bash sbatch/submit_part_ev_axial_half_sporc_allocation.sh \
  --mode status --output "$AXIAL_HALF"
bash sbatch/submit_part_ev_axial_half_sporc_allocation.sh \
  --mode review --output "$AXIAL_HALF"
bash sbatch/submit_part_ev_axial_half_sporc_allocation.sh \
  --mode resume --reviewed --output "$AXIAL_HALF"
```

Unknown acknowledgements block duplicate submission. Use the explicit owned-job
`reconcile` operation with journal/phase/job after inspection; `repair` submits
only a known missing chain tail. `--use-previous` is limited to reviewed resume,
with validation before selecting the previous generation. Old benchmark review
continues to show its original single-allocation failure; the separate allocation
review describes the revised authority.

No jobs are submitted by local tests. Actual long-run CUDA/NCCL deadline saves,
official data replay, live reservation/account/QoS feasibility and eventual full
completion/evaluation remain remote checks.

## Local validation

53 new checks passed under CPU PyTorch: admission changes only the full-work
single-job budget rule; original numerical/precision/memory/restart/storage/
loader failures, owner changes, concurrent metadata changes, different historical
failures and explicit resource ceilings still block admission. Controller tests
cover seven-day requests, partial twenty-day continuations with the complete
remaining estimate retained, terminal-job review, current checkpoint origins,
fallback, unknown acknowledgements, duplicate protection, partial-tail repair,
exact historical requests, ownership/resources, maintenance/timezone/deadline
guards and completion blocking. Real Git archive and cold-source tests preserve
the historical failed summary and reject missing/changed dependencies.

A genuine two-process Gloo engine test pauses at a deadline, restores complete
state and compares its continued trajectory with uninterrupted execution,
including an injected overflow, model/optimizer, both rank RNG/mode/scaler/
generator/stream states and exposure counters. The 44 existing sparse/mixed
allocation regressions also passed. Python 3.10 grammar and Bash syntax/LF were
checked. These local checks submit no jobs and do not replace actual remote
CUDA/NCCL, full-data replay or scheduler qualification.
