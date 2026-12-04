# Explicit decay-hypothesis combinations on LW State-EV

For the targeted post-forward BatchNorm check and fresh benchmark retry, see
[initial-identity fixes](../part_ev_transport/INITIAL_IDENTITY_FIXES.md).

Implemented as an independent **Tigris, one-GH200** benchmark and reviewed
automatic-production campaign. Full model, math/integration/recovery gates,
training, evaluation, reporting and status are present. CPU tests are not
actual GH200 admission or evidence of a classification gain.

The live launcher now requests checkpoint-warning signals only for GPU compute
phases, not short CPU summaries. Already frozen jobs retain their original
settings. See [summary recovery](../part_ev_transport/COMPATIBILITY_RECOVERY.md)
before restarting any successful GPU benchmark.

Specification:
[DECAY_HYPOTHESIS_COMBINATIONS_PLAN.md](../part_ev_state_compare/DECAY_HYPOTHESIS_COMBINATIONS_PLAN.md).

## Scientific contract

| Arm | Parameters | Deployed computation |
| --- | ---: | --- |
| `control` | 2,327,462 | Unchanged all-eight, noncompact LW State-EV |
| `decay` | 2,788,358 | Same backbone plus complete soft-prong combinations |

The 460,896 additions form a late classifier readout, not feedback into particle
blocks. The native trim/embed/pair stem, all eight particle blocks, two class
blocks and classifier execute once. H8, normalized native class vector z, and
the **same post-trim physical vectors/mask** are explicit local sources.
No selected relations, compact ranks, truth assignments, observer inputs,
known-mass windows or added training losses are used.

Eight competitive width-128 slots (seven foreground, one background) make three
shared attention/GRU/FFN updates. Weak attached physical locality applies only
to foreground slots in rounds two/three. Final membership is the actual A3,
renormalized over all eight slots in FP64. Slot momenta are **sums**, not means;
including background conserves retained jet momentum. Invalid padding is
sanitized in the new head before reductions, not overwritten inside native
particle states.

The 264-feature slot view combines shrunk content, final slot state and eight
physical/support descriptors. It forms 21 unordered pairs, 105 pair-plus-
bachelor hypotheses and 105 disjoint two-pair hypotheses. All 231 execute; the
21 pair embeddings are computed once and reused. Higher families are streamed
in 32-candidate chunks, never constituent triplet/quadruplet tensors.

Each family has two z-conditioned pooling queries and exactly one null.
Evidence is divided by the fixed nominal family count, not the supported count
or a chunk count. Duplicating hypotheses and their nominal count cannot create
extra evidence. Arity and occupancy support null unsupported combinations while
retaining generic slot/background/native information for singletons.

The fixed 715-feature fusion produces a centered ten-logit residual. **Only the
final bias-free projection starts at zero**; the entire branch executes at
identity initialization. New initialization uses isolated RNG and RMS-one slot
seeds. No parameter or native dropout/trimmer RNG is silently reinitialized.

Neural training linears use FP16 autocast, except named FP32 GRU gate math and
final correction projection. Norms/scores/streaming statistics/residuals use
FP32. Locality, authoritative memberships/content/momenta/Gram matrices,
physical descriptors and log-support use FP64 on the GPU. Inference preserves
those FP64 physical computations with FP32 learned operators.

Pure non-reentrant checkpoints cover the core/compact views, shared pair
encoder and higher-family encoder/statistic chunks. They contain no RNG or
native forward calls. Their exception-safe boundaries close saved-tensor hooks
before re-raising. No memberships, duals or per-jet live graphs are stored on
model objects or in persistent training caches.

Materially spacelike valid vectors or negative energy fail the physical
contract; smaller roundoff is counted, not used to repair the vectors.
Regularized roots/rapidity/chord features have finite zero/lightlike gradients.
There are no hidden soft-particle cuts or hard assignment/capacity constraints.

## Grouping-only follow-up: not automatically queued

`grouping_control.py` defines and tests the planned generic per-slot head:
the same core/physical views/fusion, three independent 264→105→64 encoders and
three M=7 null readouts. It has **2,788,441 total parameters**, 83 more than the
structured candidate. It has no structured encoders or hypothesis tables and
is **not FLOP-matched**.

This is a follow-up component, not an admitted production arm. The CLI still
has only native control and decay candidate. Training that control requires
separate review and benchmark admission; it is not a hidden third full run.
A credible structural-mechanism claim needs this comparison and additional
matched seeds, not just favorable hypothesis weights.

## Queue benchmark → automatic production

Commit and push these files first. Then run **on Tigris**:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

DECAY_ROOT="${PWD}/checkpoints/part_ev_decay_hypotheses/decay_$(date -u +%Y%m%dT%H%M%SZ)"
printf 'Campaign: %s\n' "${DECAY_ROOT}"

bash sbatch/submit_part_ev_decay_hypotheses.sh \
  --mode plan --platform tigris --control-mode fresh \
  --output "${DECAY_ROOT}"

bash sbatch/submit_part_ev_decay_hypotheses.sh \
  --mode pipeline --platform tigris --control-mode fresh \
  --output "${DECAY_ROOT}" --reviewed

squeue --me -o '%.18i %.44j %.12T %.12l %R'
```

This explicitly authorizes **two fresh full trainings**, not just the new
candidate: matched one-GH200/native-BN LW State-EV and explicit decay hypotheses. Historical
two-A100/SyncBN results are not silently substituted as the control.

Initial jobs are prepare → paired benchmark → summary → dispatch. Summary runs
after any benchmark outcome but fails if evidence is incomplete or invalid.
Dispatch depends on a successful summary, independently rechecks all admission
artifacts and live limits, then queues the two independent train → evaluate
chains and a report after both evaluations. There is no concurrency cap or
three-day segmentation. Failed admission cannot authorize production simply
because Slurm printed `COMPLETED`.

To queue only the benchmark, use `--mode benchmark` instead of `pipeline`, omit
`--reviewed`, and retain the same explicit control policy. After reviewing a
successful benchmark, authorize production separately:

```bash
bash sbatch/submit_part_ev_decay_hypotheses.sh \
  --mode dispatch --output "${DECAY_ROOT}" --reviewed
```

Do not resubmit a new pipeline to recover an existing one. Successful dispatch
is idempotent; unknown or partial submission journals block blind retries.

## Explicit control reuse

Instead of `--control-mode fresh`, use:

```bash
--control-mode reuse --control-run /absolute/completed/production/runs/LW_STATE_EV_CONTROL/seed_101
```

Reuse queues only the candidate training, but the disposable benchmark still
times both architectures. Preparation audits the donor's versioned native-only
source/initialization/environment/data/recipe/runtime identity, complete
training and restart accounting, fifty checks, selected whole checkpoint and
all full-5M prediction hashes and metrics. Reports reauthenticate it read-only.
Missing or incompatible evidence fails; it never silently launches a fresh
control. An older control without the required scoped identity needs a
separately reviewed compatibility bridge or an explicit fresh choice.

Native construction is isolated in `native.py`. Unrelated method/docs additions
are excluded from the scoped identity; actual native loader, precision,
optimizer, preprocessing or execution changes cannot be waived. A control
owner prevents duplicate compatible control submissions.

## Resources and measured admission

| Phase | Requested walltime | Resources |
| --- | --- | --- |
| Prepare | 2h | CPU only, 8 CPUs, 64 GiB |
| Paired benchmark | 5h30m | One GH200, 12 CPUs, 128 GiB; 5h internal deadline |
| Summary | 15m | CPU only, 2 CPUs, 4 GiB |
| Dispatch | 30m | CPU only, 2 CPUs, 4 GiB |
| Each training / evaluation | Measured separately | One GH200, 12 CPUs, 128 GiB |
| Report | 1h | CPU only, 2 CPUs, 8 GiB |

Existing interpreter:
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`.
Existing dataset: `/home/ryreu/atlas/datasets/JetClass`. Default account:
`reu-aisocial`. No installations, environment changes or dataset copies.
Batch 512, native BN, world size one, two train/two validation workers,
Torch/OMP/MKL four threads and OpenBLAS one. No NCCL or DDP initialization.

The disposable paired benchmark includes:

- Actual-device FP64 slot/GRU/locality/combination-gradient and null/count-pooling
  references; conservation and finite zero/lightlike physical derivatives.
- Source/RNG/native-gradient parity at zero final correction, active full-model
  dense comparisons, foreground/particle permutation, retained-vector provenance
  and lengths 1/2/3/4/7/17/65/97/128 with irregular masks.
- A forward call audit proving all 231 hypotheses execute even on unsupported
  arities, exactly three slot rounds, one key/value projection and one reused
  pair encoding. No cheap zero-correction shortcut.
- Sixteen successful actual Ranger updates within 32 attempts, including every
  intended new component; controlled overflow with no parameter/Lookahead step,
  then a finite update. Forward/physical failures are not AMP calibration skips.
- Exact immediate full-state restore; seven-update reference/repeat/disk/
  resume-after-three trials crossing Lookahead and validation; actual ROOT
  train/validation cursor replay followed by saved-RNG restoration.
- Twenty warmup plus 4,200 real ROOT attempts in 1,000/1,000/1,000/1,000/200
  windows, actual skips/scales/LR/Lookahead and sampled input multiplicities.
- Full-128-particle batch-512 training stress (10 + 40), allocated peak below
  90% of actual GPU capacity, reserved peak, process/loader high water and
  whole-job Slurm cgroup peak where available.
- 128k streaming validation, full-length batch-512 eval stress, batch-256
  throughput (10 + 20) and batch-one latency (10 + 100). Inference is FP32
  neural math **with FP64 geometry/reductions**, not entirely FP32 arithmetic.
- Whole-candidate strict reload, complete restart transfer/write/read/load,
  finite-file 100k prediction processing/I/O, synthetic full-5M merge/metrics,
  and bounded two-event/17-particle profiles of all stages.

The slowest measured real-training window projects 1M attempts, plus 50 full
training validations, checkpoint writes and startup. A 30% margin is added.
Evaluation uses finite-file processing/I/O and whole-population metric costs.
Default reviewed ceilings are **480h train / 24h evaluate**, also limited by
live Slurm account/partition/QoS checks. Recommendations exceeding a ceiling
fail admission; they are never clamped into an insufficient request. No speed
or accuracy retention is assumed in advance.

## Frozen training and final validation

Fresh seed 101; original official 100M training pool and Ranger recipe;
1,000,000 **attempted** updates, 512M nominal clean exposures. Record successes
and AMP skips separately. Fifty continuous-stream checks at every 20,000
attempts, 1.28M events/check—not full dataset epochs. First LR decay is attempt
700,001; final LR is 1e-5. No extra clipping, regularization or losses.

Select the first maximum validation accuracy. Full balanced 5M validation then
reports accuracy, macro OVO/OVR AUC, confusion and every established rejection
point at that same checkpoint. Keep thresholds, pass counts, achieved/target
efficiencies and zero-background limits. Counting and signal-threshold
uncertainty are separate, not a joint or seed-significance estimate. Reports
include paired correctness counts because the models share events.

Frozen descriptive slices are jet pT `[0,500,650,800,1000,inf)` GeV and constituent
count `[1,16,32,64,96,129)`, left-closed/right-open. Slice accuracies/confusion
are not used to select checkpoints. The independent 20M test set stays unopened.

## Review, status and recovery

```bash
bash sbatch/submit_part_ev_decay_hypotheses.sh \
  --mode review --output "${DECAY_ROOT}"

bash sbatch/submit_part_ev_decay_hypotheses.sh \
  --mode status --output "${DECAY_ROOT}"
```

Status reads only JSON metadata/logs and Slurm, not model or dataset payloads.
It includes every recorded validation check, matched-cutoff comparisons and
percentage from the last observed update to the next 20k boundary. Reaching
the boundary is not the same as completing validation; stale logs are labeled.

Each training keeps atomic `last.pt` every 1,000 attempts and immediately before
and after validation, plus first-best selected weights. It stores the complete
Ranger moments/slow weights/counter, scaler, model/BN buffers, Python/NumPy/CPU/
CUDA RNG, native trimmer counters and both data cursors. Latest is not best.
Selected checkpoints remain separate; at most fifty per arm are budgeted.

Before its deadline the worker saves progress and exits 75; a genuine failure
also blocks afterok successors. No automatic split, cancellation, restart from
best-only weights or architecture change. Explicit same-platform recovery:

```bash
bash sbatch/submit_part_ev_decay_hypotheses.sh \
  --mode resume --arm decay --output "${DECAY_ROOT}" --reviewed
```

Use `--arm control` for its own stopped fresh control. Recovery requires all
relevant old jobs/dependencies to be terminal in accounting, authenticates
latest state, and queues the remaining train/evaluate/report chain. A completed
training skips retraining. Missing/ambiguous accounting is not permission for a
duplicate. No jobs are cancelled by this command. Review obsolete pending
dependencies yourself before recovery if necessary.

Exact stream replay consumes allocation time but no new optimizer exposure;
saved RNG is restored after replay and before the next forward. Evaluation
resumes from hashed finite-file prediction sidecars for the same selected
checkpoint. No caches of the training population or dual variables are needed.

## Isolation and storage

All outputs live below `checkpoints/part_ev_decay_hypotheses/<new-name>/`. Source is a
committed Git snapshot with complete file hashes; workers import that snapshot,
not a later live checkout. Pulling subsequent changes cannot alter frozen jobs.
Dirty Python/shell/preprocessing files block freezing. Workers disable bytecode
writes and reject source/environment/native-attention/driver identity drift.

Installed Weaver source is pinned and actual native-forward identity is recorded
at preparation. The explicit adapter is checked against native outputs, retained
sources, gradients, RNG and call order on the actual deployment. Strict loading
also checks the fixed index/lookup/incidence buffers; changed tables or
native-only checkpoints fail. Actual GH200 admission remains required.

Initial owned allowance including benchmark and the shared 4-GiB reserve is
approximately **11.06 GiB fresh** or **8.63 GiB reuse**. Already owned output is
subtracted. Other campaigns' speculative reservations are advisory, not a hard
gate; genuinely insufficient free space still blocks. No cleanup is automatic.
Actual GPU-hours use scheduler allocations including retries, not just training
loop timers. Tiny profiler-visible FLOPs are not whole-corpus FLOPs.

## Local validation

```powershell
$evDecay hypothesesTests = @(rg --files tests -g 'test_part_ev_decay_hypotheses_*.py')
.venv/Scripts/python.exe -m pytest @evDecay hypothesesTests -q
```

On Bash, `python -m pytest tests/test_part_ev_decay_hypotheses_*.py -q` also works.
CUDA-specific tests are
skipped on a CPU developer machine; the queued benchmark enforces their
equivalent actual-device gates before production. Operational tests use fake
Slurm commands and temporary repositories, never real job submissions.

