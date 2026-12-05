# Three independent SPORC duplicates of the Tigris ideas

For the narrowly scoped hypothesis/decay-logit and SPORC modes active-reference retries,
see [SPORC_PARITY_RETRIES.md](SPORC_PARITY_RETRIES.md). Use fresh snapshots; it does
not change existing jobs, Tigris behavior, or other methods' scientific contracts.

This is an **additive SPORC launcher**, not a migration or replacement of the
Tigris campaigns. Existing Tigris launchers, models, environments, frozen sources,
outputs and job dependencies are unchanged. Pulling this implementation cannot
change already-frozen jobs.

There are **three candidate production trainings total**, not six: no new full
LW State-EV control is trained. Each benchmark uses a disposable native reference
for integration checks and timing only; it has no production run or deployment.
No cross-platform checkpoint transfer or automatic cancellation is performed.

## Methods and fixed training contract

| CLI model | Original implementation reused unchanged | Candidate parameters |
|---|---|---:|
| hypothesis | Class-hypothesis-conditioned relational readout | 2,826,662 |
| transport | Globally coordinated attention in the last four blocks | 2,361,414 |
| decay | Explicit decay-hypothesis combinations | 2,788,358 |

All candidates retain the original **all-eight-block, width-32 layerwise
State-EV backbone** (2,327,462 parameters before each extension), model arithmetic,
initialization, losses, precision exceptions, checkpointed contractions and
method-specific source/physics contracts. Transport modifies attention
normalization in the final four blocks; it does **not** restrict State-EV itself
to four blocks.

Training uses two same-node A100s on SPORC tier3, SyncBatchNorm, DDP with
`find_unused_parameters=False`, global batch 512 / local batch 256, seed 101,
Ranger, 1,000,000 attempted updates and 50 validations. Each validation follows
20,000 updates and processes 1,280,000 validation jets; it is not a dataset epoch.
AMP-skipped updates remain explicitly counted under the original recipe.
Checkpoint selection uses accuracy. Final evaluation is FP32 on the complete
5M validation population; no independent-test data are opened.

These models and hyperparameters are unchanged from Tigris, but two-A100
SyncBatchNorm and one-GH200 native BatchNorm are not runtime-identical controls.
Historical comparisons must retain those labels. No promise of additional
accuracy or cross-platform bitwise identity is made.

## Queue all three benchmark-to-production pipelines

First commit/push these new files locally. On **sporcsubmit**, pull the changes,
then run:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  evideas_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  for evideas_model in hypothesis transport decay; do
    evideas_root="$(pwd -P)/checkpoints/part_ev_ideas_sporc/${evideas_model}_${evideas_stamp}"

    bash sbatch/submit_part_ev_ideas_sporc.sh \
      --mode plan --model "${evideas_model}" --output "${evideas_root}"

    bash sbatch/submit_part_ev_ideas_sporc.sh \
      --mode pipeline --model "${evideas_model}" --output "${evideas_root}" \
      --reviewed
  done

  squeue --me -o "%.18i %.45j %.12T %.12l %R"
)
```

Each method has its own fresh output and independent chain:

```text
prepare (CPU) -> benchmark (2 A100s) -> summary (CPU) -> dispatch (CPU)
                    afterany summary; failed evidence makes summary fail
                                                      |
                                                      v
                                         train (2 A100s, candidate only)
                                                      |
                                                      v
                                         evaluate (1 A100) -> report (CPU)
```

There is no cross-method dependency, array throttle, paired-control training,
three-day segmentation, or new Tigris submission. The chain is eligible to run
independently of its Tigris counterpart.

`--reviewed` on pipeline explicitly authorizes the later dispatcher to submit
production **only after admission passes**. Slurm COMPLETED alone does not pass
admission. The dispatcher revalidates raw evidence and checks the live partition
limit, account/resources and available disk before submitting. A failed gate
does not shorten the schedule, relax tolerances, silently select a smaller
model, or start training.

For benchmarks without automatic production, use `--mode benchmark` instead.
After a successful review, `--mode dispatch --output PATH --reviewed` explicitly
submits that candidate's production chain. Do not rerun an initial submission on
the same output; inspect its submission journal first.

## Resources and walltimes

| Phase | Allocation | Requested walltime |
|---|---|---:|
| prepare | 8 CPUs, 64 GiB host RAM, no GPU | 2 h |
| benchmark | 2 same-node A100s, 8 CPUs, 128 GiB host RAM | 5 h 30 min |
| summary | 2 CPUs, 4 GiB, no GPU | 15 min |
| dispatch | 2 CPUs, 4 GiB, no GPU | 30 min |
| train | 2 same-node A100s, 8 CPUs, 128 GiB host RAM | benchmark-derived |
| evaluate | 1 A100, 8 CPUs, 128 GiB host RAM | benchmark-derived |
| report | 2 CPUs, 8 GiB, no GPU | 1 h |

The benchmark has a five-hour internal deadline. Full training estimates use the
slowest measured rank/window plus **all 50 validations**, checkpoint writes and
startup, with a 30% margin. Evaluation uses finite-file processing, prediction
I/O and actual 5M CPU metric costs. Recommendations exceeding the reviewed
480-hour training or 24-hour evaluation ceilings fail rather than being clamped;
the live tier3 limit is also checked. Queue time and restart data replay are
not included. Do not infer production duration from benchmark job elapsed time.

The existing SPORC environment is used without installation or modification:

`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`

The launcher rejects aarch64/Tigris submission. Original Tigris commands remain
the way to submit Tigris jobs.

## What the benchmark actually checks

- Fixed restored native-reference probes, with one predetermined disposable
  warmup per model, exact initial/copied/restored state and RNG, native-path
  call coverage, FP32/AMP predictions and original gradients. Only registered
  BatchNorm running mean/variance use the existing narrow FP32 bounds after a
  forward; other shared state remains exact. No retries, optimizer steps or
  production warmup are introduced to make identity pass.
- The original method's independent FP64 math, dense active-gradient references,
  source provenance, permutation/isolation/checkpoint boundaries, and
  method-specific primitive or physical/arity checks, on each actual A100.
  These component checks deliberately use local native BN and are labelled so.
- Separate actual two-rank SyncBatchNorm/DDP forward/gradient equivalence,
  one-particle and unequal-length graphs, sixteen successful Ranger updates,
  rank-local invalid-input/I/O/stop propagation, and coherent AMP overflow skips.
- Populated full Ranger/Lookahead/scaler/BN/RNG state, exact restores, bounded
  seven-update repeat/disk/mid-resume trajectories, and real ROOT stream replay.
- Both disposable architectures from identical fresh initialization/streams:
  4,200 measured real-data updates after warmup; 40 fixed-128 stress updates;
  per-rank GPU peaks with 10% allocated-memory headroom; host/job memory;
  128k FP32 validation; full-length inference, latency and validation-batch stress.
- Full-state checkpoint I/O and strict whole-model reload; actual finite-file
  100k ROOT evaluation and prediction I/O; synthetic 5M metric **cost**, not an
  accuracy result; bounded profiles with the original method's stage names.

Local CPU tests exercise the implementations and real Gloo coordination, but
cannot establish A100 performance, NCCL/SyncBatchNorm correctness or admission.
Those gates run inside the actual queued benchmark.

## Review, progress and explicit recovery

Use the **actual printed campaign path**, for example:

```bash
EVIDEAS_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_ideas_sporc/hypothesis_ACTUAL_TIMESTAMP"

bash sbatch/submit_part_ev_ideas_sporc.sh --mode review --output "${EVIDEAS_ROOT}"
bash sbatch/submit_part_ev_ideas_sporc.sh --mode status --output "${EVIDEAS_ROOT}"
```

Status is read-only: it prints all recorded validation checks and the fraction
of updates to the next validation boundary, plus scheduler state. The percentage
is based on the last logged update, not live validation progress. It does not
read checkpoint/prediction/ROOT payloads or certify their hashes.

A reviewed explicit recovery is available after the original relevant jobs are
confirmed terminal:

```bash
bash sbatch/submit_part_ev_ideas_sporc.sh \
  --mode resume --output "${EVIDEAS_ROOT}" --reviewed
```

Recovery authenticates the latest full training state, including both rank RNGs,
optimizer/scaler/cursors and selected-checkpoint provenance. It resumes
`last.pt`, not the best-weight checkpoint, without resetting the schedule.
Completed training is audited and only evaluation/report are retried. A genuine
failure blocks successors; uncertain or partial Slurm submission journals
require reconciliation, not blind resubmission. Recovery does not cancel old
jobs automatically.

## Isolation, storage and duplicate-cluster policy

All new SPORC sources live under `part_ev_ideas_sporc`, with distinct scripts,
job names, science/launch hashes, registry owners, output paths and locks.
Model adapters pass arguments to the original factories; they do not rebind
original module globals. Frozen whole-repository snapshots and inventories
are checked on every worker. Relevant uncommitted source is rejected before
submission. Pulling new source does not edit old snapshots.

Persistent storage is limited to source/evidence, complete restart states,
selected weight files and final-validation outputs, not per-event training
caches. The owned remaining output budget plus a shared 4-GiB reserve is a hard
check; other campaigns' reservations are advisory. Monitor aggregate free space
when multiple pipelines run; no environment/data cleanup is performed.

Keep Tigris and SPORC outputs independent. Once one platform's **production**
has started and shows healthy progress, you may manually cancel the duplicate's
specific chain if desired. Benchmark completion alone is not a reason to cancel
a healthy counterpart. This implementation neither races for a cross-cluster
lock nor cancels jobs, so both may run if you allow it.

Final reports are written to `production/reports/report.{json,md}`. They include
accuracy, macro OVO AUC, the validation curve, QCD rejection with raw counts/
intervals in JSON, and scheduler allocation accounting where available.
They explicitly state that no new control was trained and that full validation
overlaps checkpoint selection; these are not independent-test or multi-seed
claims.

