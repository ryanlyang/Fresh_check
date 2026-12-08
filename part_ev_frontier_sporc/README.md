# Four independent SPORC frontier candidates

For the phase-boundary allocator correction and fresh retry commands, see
[MEMORY_LIFECYCLE.md](MEMORY_LIFECYCLE.md). Old frozen campaigns/evidence are
unchanged; the 90% memory ceiling and scientific recipe are not relaxed.

For the manybody-specific read-only memory report and fresh retry sequence, see
[MANYBODY_MEMORY_RECOVERY.md](MANYBODY_MEMORY_RECOVERY.md). Inspect the historical
records before assuming the headroom rejection was allocator-cache pressure.

The SPORC frames counter-selection correction is described in the
"Frames control/candidate counter selection" section below. Use a fresh snapshot;
pulling changes does not patch already queued campaigns.

This adds SPORC duplicates of the **full, noncompact, all-eight LW State-EV**
candidates: shower grammar, distributional class-template matching, factorized
many-particle interactions, and state-adaptive physical frames. It does not
edit the existing Tigris launchers, snapshots, queues, environments or outputs.
No cross-platform checkpoint transfer, automatic cancellation, or extra full
control training is authorized. Each disposable benchmark does time a native
LW State-EV control; that is not a production training.

## Execution and eight-day policy

Preparation → two-A100 benchmark → CPU evidence summary → CPU dispatch →
candidate training → full validation evaluation → report.

Each method is independent. The benchmark must pass the original method's
scientific gates **and** the new distributed gates. An exit code of zero,
`summary.json`, or a hand-edited `passed` flag alone cannot authorize training:
dispatch reconstructs admission from authenticated raw evidence. Preparation
builds and seals grammar's **x86_64** C++ backend; it never reuses an aarch64
binary or rebuilds it inside a training worker.

| Phase | GPUs | CPUs | Host RAM | Requested time |
| --- | ---: | ---: | ---: | --- |
| Preparation | 0 | 8 | 64 GiB | 2 h |
| Benchmark | 2 same-node A100s | 8 (grammar: 16) | 128 GiB | 5 h 30 min |
| Summary / dispatch | 0 | 2 | 4 GiB | 15 / 30 min |
| Each training allocation | 2 same-node A100s | 8 (grammar: 16) | 128 GiB | **192 h** |
| Evaluation | 1 A100 | 8 (grammar: 16) | 128 GiB | Measured, up to reviewed 24 h |
| Report | 0 | 2 | 8 GiB | 1 h |

All jobs use `tier3`, the existing `part_ev_screen_sporc` interpreter, and no
environment installation. Training has local batch 256, global batch 512,
SyncBatchNorm, FP32 master parameters and the existing AMP policy. Validation
is root-only at global batch 512 in FP32, using the synchronized model's
evaluation statistics. The sole full candidate keeps seed 101, Ranger,
**1,000,000 attempted updates and 50 checks at 20,000-update intervals**.
AMP skips consume an attempt and input batch; they do not advance Ranger.

The recommended **total** training duration is reported honestly, including
50 validations, measured full-state/selection writes, cold start and a 30%
margin. It can exceed 192 h or even the partition's single-job limit. It is
never clipped to make the experiment appear faster. `train_hours=192` is
the allocation cap; `estimated_total_train_hours` is the prediction. The
minimum allocation-count estimate excludes replay and queue time.

Training's internal deadline and Slurm batch warning start shutdown **one hour
before the 192 h end**. Both ranks finish their current coordinated operation,
save complete state, then leave with incomplete exit 75. There are at most
191 h of nominal compute per allocation; checkpointing or an operation already
in flight can consume part of the margin. A hard kill is still possible, so
periodic 1,000-attempt checkpoints and pre/post-validation transactions remain.
`torchrun` may report worker exit 75 as launcher exit 1; either is non-success
and intentionally blocks downstream `afterok` jobs. No automatic segment or
requeue loop is installed.

## Plan and queue in reverse order

First commit/push these relevant files locally and pull them on **sporcsubmit**.
The commands below are for that host, not the local Windows workspace.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

EVFRONT_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
export EVFRONT_STAMP

# Read-only previews first. Save this timestamp for review/resume commands.
for model in grammar template manybody frames; do
  bash sbatch/submit_part_ev_frontier_sporc.sh \
    --mode plan --model "${model}" \
    --output "${PWD}/checkpoints/part_ev_frontier_sporc/${model}_${EVFRONT_STAMP}"
done
```

After reviewing the plans, queue the four independent pipelines:

```bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  : "${EVFRONT_STAMP:?Run the planning block first}"

  for model in grammar template manybody frames; do
    bash sbatch/submit_part_ev_frontier_sporc.sh \
      --mode pipeline --model "${model}" \
      --output "${PWD}/checkpoints/part_ev_frontier_sporc/${model}_${EVFRONT_STAMP}" \
      --reviewed
  done

  squeue --me -o '%.18i %.44j %.12T %.12l %R'
)
```

This reverses the observed Tigris submission order (frames, manybody, template,
grammar). Submission order is **not a guarantee of Slurm start order**. There
are no dependencies between methods and no concurrency cap. Partial submission
does not roll back successful earlier submissions: inspect the printed campaign
paths/journals before retrying, and use a new timestamp only for genuinely new
campaigns. Do not blindly rerun the four-model loop after an ambiguous response.

`--mode benchmark` queues preparation/benchmark/summary **without** production
authority. A later explicit `--mode dispatch --reviewed --output ...` can admit
that candidate without rerunning an already passed benchmark. `--mode pipeline`
queues the dependent dispatch job immediately, so no manual step is required
after a successful admitted benchmark.

## Review, progress and explicit continuation

Use the **actual** printed campaign directory, for example:

```bash
EVFRONT_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_frontier_sporc/grammar_${EVFRONT_STAMP}"

bash sbatch/submit_part_ev_frontier_sporc.sh \
  --mode review --output "${EVFRONT_ROOT}"

bash sbatch/submit_part_ev_frontier_sporc.sh \
  --mode status --output "${EVFRONT_ROOT}"
```

After a planned stop, timeout, or recoverable interruption, wait until **all
previous jobs in this candidate's chains are terminal** (including blocked
evaluation/report jobs). Inspect accounting, logs, status and the restart
pointer. Then request another 192 h allocation:

```bash
bash sbatch/submit_part_ev_frontier_sporc.sh \
  --mode resume --output "${EVFRONT_ROOT}" --reviewed
```

Resume audits the complete checkpoint, ordered optimizer registration,
validation history and ownership. It never restarts from selected/best weights.
A live previous allocation, unresolved submission intent, health-failure marker,
changed source/environment/backend, or inconsistent state blocks continuation.
If Slurm leaves an invalid-dependency job pending rather than cancelling it,
inspect it and cancel **only that owned, obsolete job** before reviewed resume;
the launcher does not cancel jobs automatically.

If and only if the newest checkpoint is corrupt, separately inspect the
previous generation and use `--mode resume --reviewed --use-previous`. This
writes an explicit fallback audit and may replay/recompute the abandoned
generation. It never silently falls back. A bounded allowance of eight reviewed
continuations is enforced. Ambiguous `sbatch` acknowledgements remain durable
unknown intents; use `--mode reconcile --reviewed --journal ... --phase ...
--job ...` only after identifying the unique matching Slurm job. Reconciliation
does not submit a job. Partial production tails require reviewed dispatch.

## Complete continuation and storage

Each checkpoint contains a shared strict whole-model state, RAdam moments and
successful step clocks, Lookahead slow weights/counter, attempt/skip/LR progress,
validation phase and committed record/selection references, physical health
populations and timing. Each rank separately retains its GradScaler, Python,
NumPy, CPU and **both visible CUDA RNG generators**, module modes, trimmer
counter, and private train/validation loader-generator state.

Raw rank-sharded ROOT streams are replayed deterministically to the committed
cursor **before restoring model RNG/modes**; generator states are checked.
Prefetched worker buffers are deliberately not serialized. Replay costs
allocation time, can grow on later continuations, and is excluded from the
total projection. Evaluation/report publication after the final committed
check does not replay a million training batches merely to finalize.

Two complete restart generations are retained, plus only the selected weights
referenced by those generations and one final selected byte copy. All 50 small
check records remain. At most fifty 100k-event FP32-logit/int64-label validation
chunks are retained (about 0.224 GiB uncompressed in total). Disposable probes have a
4 GiB ceiling; source 256 MiB; grammar backend 128 MiB; logs 256 MiB. No per-step
checkpoint archive or dataset cache is created. Planning prints the method's
owned budget plus a 4 GiB free-space reserve. Already materialized owned
artifacts are credited; unrelated campaign reservations are advisory, not a
hard sum. Concurrent runs can still exhaust shared storage—monitor it.

The pointer is the validation commit point. Pre-commit validation artifacts
can be reclaimed only inside the owned writer's directory; committed records,
both generations' selection references, foreign files and other campaigns are
not deleted. Finite validation chunks are hash-authenticated and resumable.

## Scientific adaptations and verification

The four original mathematical heads, parameter counts, input preprocessing,
loss and full schedule are unchanged. SPORC necessarily changes training
execution from native one-GH200 BatchNorm to two-A100 SyncBatchNorm and
rank-sharded/native-trimmed streams; these are **not runtime-identical trials**.
Grammar additionally has zero-valued parameter dependencies inside its wrapped
forward so singleton trees produce explicit zero gradients for unused latent
components. This changes no logits or RNG draws, adds no parameters, and lets
DDP run without unused-parameter graph traversal. Zero gradients participate
in the shared Ranger clock/momentum evolution rather than leaving an unused
parameter's clock behind. The unequal/singleton rank cases are admission gates.

The benchmark executes original independent math/gradient/physics/scaffold/
precision/active-head proofs locally on each A100 with native BN, **plus**
actual two-rank SyncBN identity and manual gradient-reduction references,
coordinated one-rank overflow/error/stop handling, actual learning, exact disk
serialization and bounded numerical continuation, a tiny isolated validation
transaction, real rank-sharded ROOT model replay, profiles, complete-state I/O,
4,200-update timing windows, FP32 streaming/inference, finite-file evaluation,
and method-specific pathological workloads. Exact serialization/discrete/RNG
checks are distinguished from tolerance-based floating trajectories. The short
diagnostic transaction does not change the production 20k interval or invent
optimizer history.

Admission also checks both ranks' GPU peaks, live allocation growth, process
trees/cgroup OOM evidence, scaler skips, grammar backend identity, physical
fallback populations where relevant, prediction/sidecar reload, measured
serialization size, evaluation ceilings, and live partition/account requests.
Only train and validation data are inventoried/opened. Independent test data
remain sealed; reported final full validation is not an independent-test or
new matched-control accuracy claim.

Local CPU tests can verify model math, state/transaction logic, real Gloo
coordination and rejection gates. They **cannot** establish CUDA AMP/SyncBN,
A100 memory, x86_64 native backend or Slurm feasibility. Those remain the
remote preparation/benchmark admission checks. No job is submitted by tests.

## Frames control/candidate counter selection

The original frames benchmark `22218687` failed in validation of the disposable
native control with `Missing physical forward counters`. Validation selected the
counter requirement from the campaign's `frames` label, even though that model
was the native `control` arm and had no physical-frame pathway.

Streaming validation, finite-file benchmarking and final evaluation now use
the same actual-arm predicate that training already used:

```python
cfg.method == 'frames' and model.study_architecture == 'frames'
```

The native control records its exact jet population without requiring nonexistent
frame observations. The real frame candidate still requires every physical
counter, correct event totals, and the unchanged physical-support admission
rules. Missing/partial counters and incorrect populations remain fatal. Neither
the physical model nor numerical tolerances, full backbone, recipe, batch sizes,
eight-day allocation policy or other method implementations are changed.

Focused CPU regression tests execute the actual full native control and frame
candidate on a 512-jet validation batch, prove the candidate still rejects lost
instrumentation, and test both streaming/finite-file paths with missing, partial
and incorrect counter fixtures. No external dataset or independent test data
is opened. Actual A100/SyncBatchNorm admission remains a remote benchmark check.

Local verification for this correction: **234 frontier tests passed, 2 skipped**
(including all 13 focused counter regressions); **44 adjacent native frame-model
and evidence tests passed**. The skips are unavailable real CUDA allocator and
CPU/Gloo transport checks, not successful GPU/DDP evidence. Bash syntax and diff
checks passed. No jobs, RC environments or existing campaign artifacts changed.

After committing/pushing locally, preview a fresh pipeline on **sporcsubmit**:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
FRAMES_COUNTERFIX="${PWD}/checkpoints/part_ev_frontier_sporc/frames_counterfix_$(date -u +%Y%m%dT%H%M%SZ)"
bash sbatch/submit_part_ev_frontier_sporc.sh \
  --mode plan --model frames --output "${FRAMES_COUNTERFIX}"
```

Then, in the same terminal, submit when the preview is correct:

```bash
bash sbatch/submit_part_ev_frontier_sporc.sh \
  --mode pipeline --model frames --output "${FRAMES_COUNTERFIX}" --reviewed
squeue --me -o '%.18i %.44j %.12T %.12l %R'
```

The fresh snapshot includes the existing phase-boundary memory correction as
well as this counter fix. It queues prepare -> benchmark -> summary -> dispatch;
production is submitted only after fresh admission passes. Old evidence and
currently queued/running snapshots remain untouched. Do not rerun only the old
summary: the original benchmark stopped before completing its required work.
