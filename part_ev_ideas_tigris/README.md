# Tigris duplicates: selective depth routing and multiple learned modes

This adds **two independent, candidate-only pipelines** on Tigris. It does not
change the existing SPORC launchers, configurations, queued/frozen jobs, outputs,
environments or data. It also does not resubmit the other three Tigris ideas.

| CLI model | Original model reused unchanged | Parameters |
|---|---|---:|
| routing | Selective depth routing, six consumers of three native-delta groups | 2,501,270 |
| modes | Four learned cosine modes for each of ten classes | 2,331,303 |

Both use the original noncompact **all-eight-block layerwise State-EV**
backbone, standard relations, width-32 State-EV, seed 101 and the full Ranger
schedule: global batch 512, 1,000,000 attempted updates, 50 validations of
1,280,000 jets each, every 20,000 updates. Checks are not dataset epochs.
AMP skips are counted under the unchanged recipe. Best-checkpoint selection
uses accuracy; final evaluation uses all 5M validation jets, not independent-test
data.

Tigris uses **one GH200, native BatchNorm, batch 512**, two train data-loader
workers and four Torch threads. SPORC remains **two A100s, SyncBatchNorm,
batch 256 per rank**. They share model definitions and schedules, not
runtime-identical stream order or BatchNorm arithmetic. Cross-platform
comparisons must retain those distinctions.

The two original implementation plans remain the SPORC reference contracts.
This README documents the separately versioned Tigris execution extension;
it does not reinterpret an old SPORC admission as a GH200 admission.

## Queue both benchmark -> automatic-production pipelines

Commit and push all new files locally. Then run **on Tigris**, not sporcsubmit:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  evideasgh_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  for evideasgh_model in routing modes; do
    evideasgh_root="$(pwd -P)/checkpoints/part_ev_ideas_tigris/${evideasgh_model}_${evideasgh_stamp}"

    bash sbatch/submit_part_ev_ideas_tigris.sh \
      --mode plan --model "${evideasgh_model}" --output "${evideasgh_root}"

    bash sbatch/submit_part_ev_ideas_tigris.sh \
      --mode pipeline --model "${evideasgh_model}" --output "${evideasgh_root}" \
      --reviewed
  done

  squeue --me -o "%.18i %.45j %.12T %.12l %R"
)
```

Each model is independent; there is no new concurrency cap or cross-model or
cross-cluster dependency.

The initial submission creates **prepare -> benchmark -> summary -> dispatch**.
Summary runs after any benchmark outcome, but exits nonzero unless complete
raw evidence passes admission. Dispatch waits for a successful summary and
revalidates that evidence before submitting **candidate training -> evaluation
-> report**. A Slurm COMPLETED state alone is not admission.

`--reviewed` on `--mode pipeline` explicitly authorizes this later automatic
production submission. Each model has **one** production training, with no new
full control. The benchmark's native reference is disposable and has no
production run. Benchmark/probe weights never seed production.

If you only want benchmarks, substitute `--mode benchmark`; later production
then requires `--mode dispatch --output ACTUAL_PATH --reviewed`.

Do not rerun an initial submission on the same output. If submission errors,
inspect/paste its output and durable journal before retrying; a prefix of the
chain may already be queued.

## Allocation and walltime

| Phase | Allocation | Walltime request |
|---|---|---:|
| prepare | 8 CPUs, 64 GiB host RAM, no GPU | 2 h |
| benchmark | 1 GH200, 12 CPUs, 128 GiB host RAM | 5 h 30 min |
| summary | 2 CPUs, 4 GiB, no GPU | 15 min |
| dispatch | 2 CPUs, 4 GiB, no GPU | 30 min |
| train | 1 GH200, 12 CPUs, 128 GiB host RAM | measured recommendation |
| evaluate | 1 GH200, 12 CPUs, 128 GiB host RAM | measured recommendation |
| report | 2 CPUs, 8 GiB, no GPU | 1 h |

No torchrun, DDP process group, SyncBatchNorm, three-day segmentation or automatic
allocation extension is used. Full production is one long allocation with
restart-capable checkpoints.

The existing environment is used without installation or mutation:

`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`

Preparation inspects actual train/validation ROOT metadata and content hashes,
initial model parameters, typed shared state, preprocessing and installed
sources/packages. No test split is opened. Runtime requires one visible GH200
of capability 9.0 and at least 80 GiB VRAM; it rejects a second visible GPU,
nonzero rank, wrong architecture, altered interpreter, or wrong GPU.

The benchmark's internal deadline is five hours. It measures native reference
and candidate from fresh identical rank-zero streams: 4,200 real-data updates
after warmup, fixed-128 stress, 128k FP32 validation, full-length inference,
batch-one latency, batch-512 validation stress, checkpoint reload/write I/O,
actual finite-file 100k validation processing/prediction I/O, bounded method
profiles and actual 5M metric **cost** on synthetic predictions.

Production recommendations include the slowest real-data timing window,
all 50 validations and checkpoint writes, with 30% margin. Queue delay and
restart data replay are excluded. The dispatcher checks the live partition/
account/resource limits and reviewed ceilings (default maximum 480 h training,
24 h evaluation). It never clamps a recommendation, shortens the schedule or
silently shrinks the model to fit.

## Admission and model-specific safeguards

- Native BatchNorm and single-device execution are explicit science/runtime
  identities. Old two-A100 admission files cannot authorize this campaign.
- Routing retains the actual-cast-input native-delta history, three groups, six
  consumers, null source, zero-output initialization and original FP32-sensitive
  operations. Independent FP64 source/consumer/gradient oracles, active source
  traces, permutation/isolation and the 65-particle checkpoint boundary are
  rechecked on the actual GH200.
- Routing native identity uses a fixed one-warmup-per-model disposable probe,
  exact restores/RNG and four bounded native/candidate repeat comparisons.
  There are no optimizer steps, retries or production warmups.
- Modes replaces **only** the final affine classifier, preserving all forty
  prototypes, original isolated initialization, ordinary CE and the entire
  FP32 cosine/scale/log-mean-exp head. Independent FP64 limits and gradients,
  all forty direction updates, active dense-head/native-feature gradients,
  permutations and checkpoint boundaries remain admission requirements.
- Modes' corrected fixed-warmup probe compares **H8, both class-token blocks,
  z and shared-backbone gradients under a common z loss**. It does not demand
  identical classification logits or classifier gradients from different
  heads. The fixture is the original global eight events, now all eight on
  one device; the raw evidence validator checks that single-rank shape contract.
- Only registered BatchNorm running mean/variance receive the existing narrow
  post-forward FP32 bounds. Initial/copied/restored state, parameters, other
  buffers and RNG remain exact; prediction/gradient/restart bounds are not
  widened.
- Sixteen successful actual Ranger updates, populated full optimizer/Lookahead/
  scaler state, exact disk restores, bounded seven-update repeat/disk/mid-resume
  trajectories, and actual ROOT cursor replay must pass.
- Singleton/variable-length graph connectivity, empty/nonfinite inputs,
  controlled real GradScaler overflow and the next successful update, I/O errors
  and stop propagation are tested. Invalid mode banks fail before/after updates,
  saves, restores and selected-model evaluation; there is no silent prototype
  normalization, reseeding, balancing loss or mode-count change.
- Measured peaks require 10% allocated VRAM headroom. Reports distinguish
  allocated/reserved GPU memory, process/job host memory, bounded profiler-visible
  FLOPs and true scheduler GPU-hours.

Modes retains bounded true-class responsibility/entropy/specialization
diagnostics on the first at most 16 validation batches, plus selected-head
diagnostics and counterfactual sensitivity summaries. These are detached
descriptions, not training inputs, full-population specialization estimates,
adaptive penalties or independent ablation results.

## Review, status and explicit restart

Use the actual printed campaign path:

```bash
EVIDEAS_GH_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_ideas_tigris/routing_ACTUAL_TIMESTAMP"

bash sbatch/submit_part_ev_ideas_tigris.sh --mode review --output "${EVIDEAS_GH_ROOT}"
bash sbatch/submit_part_ev_ideas_tigris.sh --mode status --output "${EVIDEAS_GH_ROOT}"
```

Status reads validation sidecars and training logs, prints every completed check
and the update percentage toward the next validation boundary, and shows
scheduler state. It does not open checkpoint/prediction/ROOT payloads or certify
their hashes. Reaching a boundary is not the same as finishing validation.

Training atomically saves the latest complete state every 1,000 updates and
before/after validation; warning/deadline shutdown preserves the most recent
complete state and exits nonzero, blocking successors. Checkpoints include raw
model parameters, BatchNorm state, full Ranger/Lookahead state, scaler, RNG,
trimmer and consumed train/validation cursors. Recovery replays the unchanged
single-rank streams then restores model RNG before continuing; replay consumes
allocation time. Never resume from best weights alone or transfer checkpoints
between SPORC and Tigris.

After the relevant old jobs are terminal and their submission/accounting
history is reconciled, explicitly authorize recovery with:

```bash
bash sbatch/submit_part_ev_ideas_tigris.sh \
  --mode resume --output "${EVIDEAS_GH_ROOT}" --reviewed
```

A completed training is audited; only evaluation/report need rerun. Incomplete,
ambiguous or partial submission journals are not blindly retried. No old jobs
are cancelled automatically.

## Isolation and storage

All new outputs live under `checkpoints/part_ev_ideas_tigris`, with new job names,
science/schema hashes, source snapshots, ownership files and locks. Relevant
uncommitted source is rejected before freezing. Every worker checks the frozen
inventory; pulling later source does not edit existing snapshots.

The original model factories, component checks, precision observers and
side-effect-free helpers are reused read-only. The new package does not rebind
their globals or change their SPORC execution policies. No new full native
control is launched or borrowed as if it were runtime-matched.

Persistent output consists of frozen sources, small evidence, complete restart
states, selected weights and resumable final-validation chunks—not per-event
training caches or retained profiler traces. Owned remaining output plus a
shared 4-GiB reserve is a hard disk gate; other campaign reservations remain
advisory. Monitor aggregate usage while both clusters run. Nothing is deleted.

SPORC and Tigris are independent races. Once one platform's **production**
is running and healthy, you may manually cancel the duplicate's specific
chain. Benchmark startup alone does not cancel anything, and both may continue
if desired.

Final reports are `production/reports/report.{json,md}`: single-seed accuracy,
macro OVO AUC, all validation checks, rejection values/counts/intervals, and
scheduler allocation costs when available. Full validation overlaps checkpoint
selection; no independent-test, matched-BN, cross-platform bitwise, multi-seed
or new accuracy-gain claim is made.

## Modes active-reference retry

For the versioned Tigris v2 separated AMP proof and the fresh **benchmark ->
automatic candidate-only production** command, see
[MODES_ACTIVE_RETRY.md](MODES_ACTIVE_RETRY.md). Independent head checks,
same-head checkpoint checks and an actual dual-signal backward/residual bridge
admit candidate AMP; the old mixed cross-head gradient check remains visible
diagnostic evidence, never relabelled as passed. Numeric bounds, full-model FP32,
model math, schedule, SPORC and routing are unchanged. The original GH200
benchmark admission gates and runtime checks still apply.

