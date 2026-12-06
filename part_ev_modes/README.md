# Four learned modes per class on full layerwise State-EV

Implemented for **SPORC tier3**, with an independent frozen-source campaign
under `checkpoints/part_ev_modes/`. Nothing submits on import. This implementation
does not change any existing job, campaign, environment, dataset or installed
Weaver source. Actual A100 benchmark admission is still required; local tests
do not establish a classification gain or a measured production walltime.

## Model and experiment

Build the full original eight-block, width-32, noncompact layerwise State-EV
first, including its original classifier and class-token initialization. Replace
only the final 128-to-10 affine head with ten banks of four learned width-128
prototype directions. The unchanged original normalized class token is its input.

Both features and prototypes use attached max-rescaled guarded L2 normalization
(`epsilon=1e-6`). Scores are bounded-global-scale cosine similarities, aggregated
as `logsumexp(modes)-log(4)`, followed by ten class biases. The whole new head
runs FP32 with autocast disabled, including its score GEMM. The original body
retains native AMP. One ordinary ten-class CE is used. All forty modes run on
every jet; labels never choose a mode or affect logits. No affine fallback,
extra loss, mode balancing, margin, teacher, centroid cache or post-step projection.

Native control: **2,327,462** parameters. Candidate: **2,331,303**, a net increase
of **3,841**. The 5,131-parameter replacement removes all 1,290 original head
parameters. QR initialization is isolated CPU FP64, signed and checked; actual
forward is FP32. Rank zero's bank/buffers are broadcast before Ranger is built.
Raw prototypes, scale and biases—not normalized copies—are optimized/saved.

Fresh seed 101; original 100M pool and Ranger; global batch 512, local batch 256;
**1M attempted updates, 50 checks every 20k**, 1.28M validation events per check.
First maximum accuracy selects the checkpoint. Final evaluation is balanced full
5M validation, not independent test data. The 20M test set stays unopened.

## Queue the benchmark and automatic follow-up

First commit/push all new files. On **sporcsubmit** run:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  MODES_ROOT="${PWD}/checkpoints/part_ev_modes/modes_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Campaign: %s\n' "${MODES_ROOT}"

  bash sbatch/submit_part_ev_modes.sh \
    --mode plan --platform sporc --control-mode fresh \
    --output "${MODES_ROOT}"

  bash sbatch/submit_part_ev_modes.sh \
    --mode pipeline --platform sporc --control-mode fresh \
    --output "${MODES_ROOT}" --reviewed

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This explicitly authorizes **two full trainings**, the native LW State-EV control
and the candidate, only after new paired benchmark admission. No concurrency cap.
For benchmarks without production authority, use `--mode benchmark` instead of
`pipeline` (no `--reviewed` needed). Planning is read-only and does not create the
output directory. Always use a fresh canonical direct child of the owned root.

The chain is prepare -> paired benchmark -> summary -> dispatch. Summary runs
after any benchmark outcome and fails unless raw evidence passes. Dispatch uses
`afterok` and independently reauthenticates evidence. A Slurm `COMPLETED` label or
a mutable pass flag alone never admits production. A real pass automatically
submits independent train -> evaluate chains, then a report after both evaluators.

| Allocation | Request |
| --- | --- |
| Prepare | CPU, 2h, 8 CPUs / 64 GiB |
| Paired benchmark | Two same-node A100s, 5h30m, 8 CPUs / 128 GiB total |
| Summary | CPU, 15m, 2 CPUs / 4 GiB |
| Dispatch | CPU, 30m, 2 CPUs / 4 GiB |
| Each production training | Two same-node A100s; measured walltime |
| Each full validation | One A100; measured walltime |
| Report | CPU, 1h, 2 CPUs / 8 GiB |

Only GPU phases receive the 900-second checkpoint warning. CPU summaries do not
receive the startup-killing warning used in older launchers. Training/benchmark
use same-node NCCL DDP/SyncBN, one process/GPU, no unused parameters, native
unequal-length shards, coordinated overflow and root-only validation heartbeats.

Existing interpreter:
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`.
No installs, alternative GPUs, automatic batch/precision/K changes or segmentation.

## Reusing a genuinely matched native control

If a compatible **completed two-A100/DDP/SyncBN control** exists, explicitly choose
`--control-mode reuse --control-run /absolute/completed/run/seed_101` in both
plan and pipeline. Supply its real run path; there is no guessed placeholder
or automatic fallback. Reuse prints one full training. K=1/nonlinear follow-ups
are not queued automatically.

Provenance checks cover source/native weights, initialization, environment,
data/preprocessing/shards, precision/BN/recipe, full checks/selection, completion,
prediction/metric hashes and terminal scheduler history. The unchanged depth-
routing SPORC pipeline can provide this control through a narrow source-audited
bridge: common contracts match exactly and every old method-local utility hash
must match the audited source retained in the new snapshot. Foreign workers are
never imported. Other legacy controls without sufficient provenance are rejected.
One-GH200/native-BN controls and historical accuracy numbers are not substitutes.

A production owner blocks silently training another compatible native control.
If the depth study already owns one, allow it to finish and explicitly review
reuse rather than bypassing the owner or changing its files. Failed reuse does
not authorize an implicit extra baseline run. Disposable paired native/candidate
benchmarks still run regardless of trained-control reuse.

## Benchmark and numerical gates

### Fixed warmup and exact-restored feature identity

Diagnostic `22196918` found the same low-instrumentation FP32 H8 error in native
repeats as native/modes comparisons: about 3.64e-6 and 4.35e-6 on the two ranks.
Later native/modes H8 comparisons were exact, all gradient comparisons passed,
and restoration/RNG were exact. This supports a first-call/kernel-history effect,
not a modes-specific body discrepancy; it does not identify a particular kernel
or authorize the original failed benchmark.

The corrected **disposable identity probe only** uses the versioned contract
`fixed_warmup_exact_restore_identity_v1`:

1. Verify exact shared construction and copy as before. Use the same batch of
   eight events/N=11, rank split, nonzero native State-EV outputs, training mode,
   trimming/dropout RNG and common-z scalar loss as before.
2. Save complete per-model weights/buffers, rank RNG/trimmer state and initial
   optimizer/scaler state. Perform exactly **one forward/backward warmup per
   model**, no optimizer updates. Record cold feature errors descriptively.
3. Require parameters, optimizer, scaler and inputs unchanged before restoring;
   require finite state and no extra BatchNorm counter advances. Warmup cannot
   conceal a forward-time parameter mutation by reloading afterward.
4. Restore both complete states and rank RNG **exactly**, including BN statistics
   and trimmer counters; clear gradients. Restore and reverify the same start
   again before each of four measurements: native A, modes A, native B, modes B.
5. Gate native/native, modes/modes and both native/modes comparisons on the
   **unchanged precision-specific feature and original-gradient bounds**. Keep
   RNG/parameters/other buffers/integer counters exact and the existing narrowly
   scoped FP32 BN-stat bound. Require one native pipeline execution per trial.

FP32 and AMP both run this contract. No retry-until-close loop, tolerance widening,
dropout/BN disabling, precision switch or smaller fixture is allowed. Raw evidence
records every restore/call count, four measured contrasts, per-feature/per-gradient
errors and cold descriptive errors. Admission independently checks coverage and
bounds against the prepared typed inventory. The policy participates in the
campaign science hash, so legacy evidence cannot silently pass the new gate.

This adds **no production warmup**. Model initialization, training/inference math,
Ranger, restart and numerical `PARITY` constants are unchanged. Subsequent timed
benchmark work and production still construct fresh models. Existing native-control
scoped provenance is unchanged by this benchmark-only correction. Existing
queued/frozen snapshots and the old diagnostic remain untouched.

After commit/push/pull, use a **new** campaign and rerun the full paired two-A100
benchmark. For benchmark-only submission:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only
  MODES_ROOT="${PWD}/checkpoints/part_ev_modes/modes_warmfix_$(date -u +%Y%m%dT%H%M%SZ)"
  bash sbatch/submit_part_ev_modes.sh \
    --mode plan --platform sporc --control-mode fresh --output "${MODES_ROOT}"
  bash sbatch/submit_part_ev_modes.sh \
    --mode benchmark --platform sporc --control-mode fresh --output "${MODES_ROOT}"
  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This does not queue production. Full GPU/ROOT/restart/memory/timing admission
must still pass before any reviewed dispatch.

The [isolated modes feature diagnostic](../part_ev_modes_identity/README.md)
investigates the later FP32 H8 mismatch without changing feature tolerances.
It uses the failed frozen campaign, not live source. Separately, real-data mask
validation now accepts finite numeric 0/1 masks as well as bool, keeping all
shape/empty/finite checks and preprocessing unchanged. New snapshots are needed.

The [scoped native-identity correction](../part_ev_state_compare/NATIVE_IDENTITY_CORRECTION.md)
uses existing FP32 bounds only for registered BatchNorm running means/variances
after forward/backward, including AMP probes. Initial/copied state, shared body
parameters, other buffers, counters and RNG stay exact. The different classifier
is still excluded from the common-feature identity comparison. Fresh benchmark
snapshots are required; old jobs are unchanged.

The benchmark includes both actual ranks: independent FP64 normalization/scoring/
gradient and analytic-limit oracles; native H8/class-block/z feature and common-
probe gradient parity; active candidate gradients, actual whole-head precision;
16 successful original Ranger updates within 32 attempts, with **every prototype
direction moving**; global-batch DDP equivalence at common N without dropout;
singleton/unequal-length ranks and 65-query checkpoint recomputation; controlled
one-rank overflow, degenerate-head rejection, full seven-update repeat/disk/
resume state trials; and real ROOT train/validation cursor replay with RNG restore.

Measured arms each get 20 warmup + 4,200 real ROOT attempts in windows
`[1000,1000,1000,1000,200]`; N=128 local-256 stress; 128k end-to-end FP32 validation;
strict full-model reload; N=128 batch-256 throughput and batch-one latency;
batch-512 validation stress; actual checkpoint transfer/write/load and 100k-file
prediction I/O; synthetic 5M merge/real metric costs; tiny per-rank profiles.
Record actual trimmed lengths, skips/scales/Lookahead, initialization, all forty
direction changes, GPU/driver identities, both devices' peaks, process-family
and available whole-job cgroup high-water memory. Global throughput uses the
slowest rank, not a double-counted sum. Both device peaks must be below 90%.

Frozen numerical bounds are in `config.py`. Missing evidence, nonfinite or
degenerate prototype state, sustained skips >=5%, incomplete ranks, stale source,
bad identities or excessive recommendations stop dispatch. No tolerance relaxation,
reinitialization or alternate model repairs a failed gate automatically.

Per-arm training projection includes full attempt/check/write budgets plus 30%:
`1M*slowest_window_seconds_per_attempt + 500*128k_validation_seconds +
1102*latest_write_seconds + 51*selected_write_seconds + startup`.
Evaluation uses 5M inference, finite-file startup/I/O, load, merge/metrics and 30%.
Recommendations above 480h train / 24h evaluate (or stricter live limits) fail,
never clamp. Queue and restart replay are extra uncertainties. Allocated training
GPU-hours count both GPUs during validation/peer waiting too.

## Review, progress and recovery

After assigning `MODES_ROOT` to the printed existing campaign path:

```bash
bash sbatch/submit_part_ev_modes.sh --mode review --output "${MODES_ROOT}"
bash sbatch/submit_part_ev_modes.sh --mode status --output "${MODES_ROOT}"
```

Status is a read-only JSON display of every completed validation check, matched-
cutoff comparisons, scheduler phases, stale logs and percent to the next 20k
boundary. Boundary reached is not validation completed. It reads no checkpoint,
prediction or dataset payload. If benchmarks alone were authorized, separately
queue admitted production with `--mode dispatch --output "${MODES_ROOT}" --reviewed`.

Full latest state is atomic every 1,000 attempts and before/after validation,
including shared raw parameters/BN/Ranger moments/slow weights and both ranks'
scalers/RNG/trimmers/cursors. There is one shared persistent model/optimizer copy,
not two. Latest and first-best selected weights are separate. A cooperative stop
exits 75 and blocks evaluation. Same-platform/world-size explicit recovery:

```bash
bash sbatch/submit_part_ev_modes.sh \
  --mode resume --arm modes --output "${MODES_ROOT}" --reviewed
```

Use `--arm control` only for this campaign's fresh control. Old arm/report jobs
must be terminal with unambiguous accounting. No cancellation, checkpoint reset,
best-only resume, platform migration or overlapping retry is automatic. Replay
each rank's own consumed stream before restoring its model RNG. Full validation
resumes only from hash-bound chunks for the same selected checkpoint.

## Storage, reporting and interpretation

Initial owned budget including one shared 4-GiB reserve is approximately
**10.85 GiB fresh**, **8.43 GiB reuse**. Actual free space must cover remaining
owned output plus reserve; other campaigns' speculative reservations are advisory,
including corrupt/stale foreign records. No cleanup or dataset/feature cache.

Reports retain accuracy/AUC/confusion, all established QCD rejection points,
counts and counting/threshold uncertainty, equal-cutoff curves, skips/precision/
capacity/provenance, measured costs and available scheduler allocation GPU-hours.
Head diagnostics include cosine matrices, log radii, bounded scale/biases,
responsibilities, entropy of mean usage **and** mean conditional entropy; high
uniform occupancy is not specialization. True-class diagnostics sample at most
the first sixteen validation batches per check, explicitly not full-population
mode statistics. Intervention fixtures are sensitivity tests, not trained controls.
No adaptive reseeding, balancing, merging or regularizer responds to collapse.

A native-versus-multimode gain alone cannot isolate modes from direction
normalization/global scale/FP32 scoring. Separately reviewed K=1 cosine and
near-capacity nonlinear-head studies are needed to attribute a promising result.
No classification or speed improvement is promised before the real runs.

## Developer checks

The SPORC active-parity benchmark uses the explicit
`sporc_modes_active_orthogonal_v2` verification policy described below. Numeric
tolerances, model math, all training paths and Tigris verification are unchanged.
See [SPORC parity retries](../part_ev_ideas_sporc/SPORC_PARITY_RETRIES.md)
for the earlier failure context and original v1 evidence. A fresh benchmark is
required: neither the failed v1 snapshot nor the isolation diagnostic authorizes
production under v2.

```powershell
$modeTests = @(rg --files tests -g 'test_part_ev_modes_*.py')
.venv/Scripts/python.exe -m pytest @modeTests -q
```

Tests exercise independent math and extreme normalization, native feature/RNG/
gradient preservation, all-mode learning, real CPU/Gloo coordination, full Ranger
restart/validation recovery, source freezing, fake-Slurm dependencies and durable
intent/idempotence, control reuse/bridge/ownership, evidence forgeries and storage
override. CUDA/SyncBN tests are skipped on CPU-only developer machines; their
actual-device equivalents are mandatory in every new benchmark. No tests submit
real jobs. Source/data/environment integrity checks remain enabled.

## SPORC AMP verification v2: separate factors, then close the backward bridge

Isolation job **22212836** found both same-head checkpoint comparisons and the
independent head checks within their existing bounds on both ranks. Full FP32
comparisons passed. The small three-particle **cross-head full-model AMP gradient**
comparison still failed (worst observed tolerance ratios about 1.60 and 3.06).
The 65-particle AMP fixture passed. These observations suggest amplification of
small head/backward differences; they do **not** establish that the mismatch is
harmless or that either model will classify better.

This is an explicitly reviewed change in **admission roles**, not a repair of
the old numeric result. The v2 policy is saved in the prepared campaign and bound
into its scientific hash. Old snapshots, tolerances and training mathematics are
not rewritten. Only the SPORC candidate's active AMP check changes:

| Component | Required evidence on each rank |
| --- | --- |
| Strict existing gates | Full-model independent FP32 oracle; control FP32 and AMP; feature identity, actual DDP, learning, boundary and complete restart checks remain mandatory. |
| Same-head AMP checkpointing | Production checkpointed/uncheckpointed, and independently oracle checkpointed/uncheckpointed. All forward tensors, every named gradient, RNG and typed state must pass. |
| Independent head math | Same detached classifier input, production versus independent scalar oracle; logits, CE, every head gradient and `dCE/dz`. Incoming activation dtype, strict FP32, and FP64 math bounds are all required. |
| Causal backward bridge | Inject the **actual full CE** signals from production and oracle into the same production backbone, with and without checkpoints. Reproduce every native parameter gradient for each source, then reproduce the **oracle-minus-production gradient difference**. An unexplained residual fails. |
| Legacy full-model cross-head AMP | Keep all comparisons, finite complete gradients and unchanged bounds. Record whether each old gradient check would pass, but its gradient result is **diagnostic, not an admitting gate**. Forward, RNG and state checks still admit/reject normally. |

The candidate AMP probe covers both three- and 65-particle fixtures (65 crosses
the 64-query checkpoint tile), actual two-rank SyncBN, local gradients without a
DDP reducer, two measured repeats, and fixed disposable warmups. Both sources'
classifier inputs must be bitwise identical before the bridge can be used. The
head-only incoming results must link back to the actual full-CE signals, and the
injected signal shape, dtype, values and SHA are checked. No arbitrary surrogate
gradient or successful-trial selection is permitted.

Every warmup/trial restores complete parameters, buffers, rank RNG and trimmers,
clears gradients and proves optimizer/scaler/inputs unchanged. Native dropout
and BatchNorm stay in training mode; only the uncheckpointed StateMessage branch
changes mode. Pre/post checks and intermediate evidence construction coordinate
rank-local failures before another SyncBN trial. Raw evidence is retained at the
existing `active_probes/modes/amp/probe_rank_<rank>.json` paths, even on failure.

A successful summary explicitly prints the new verification policy, whether
legacy gradients fit their old bounds, their worst tolerance ratio, and a warning
if they do not. It never describes the old failure as passed. Even if every
orthogonal gate passes, missing source links, nonfinite diagnostics, bad
checkpoint gradients, or an out-of-bound residual still block admission.

After committing/pushing, queue **a fresh benchmark only** on sporcsubmit:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  MODES_RETRY="$(pwd -P)/checkpoints/part_ev_modes/modes_componentfix_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Modes retry: %s\n' "${MODES_RETRY}"

  bash sbatch/submit_part_ev_modes.sh \
    --mode plan --platform sporc --control-mode fresh --output "${MODES_RETRY}"
  bash sbatch/submit_part_ev_modes.sh \
    --mode benchmark --platform sporc --control-mode fresh --output "${MODES_RETRY}"

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

Prepare: 2h CPU. Paired benchmark: 5h30m, two same-node A100s, 128 GiB host RAM.
Summary: 15m CPU. `fresh` here means a **disposable benchmark control**, not a
second authorized full control training. This command does not queue production.
Review the new two-A100 evidence before deciding production/reuse authority.
The new CUDA AMP/SyncBN checks may still fail; CPU tests do not predict that result.
