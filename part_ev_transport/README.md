# Globally coordinated attention on LW State-EV

For the embedded warmed/restored native-repeat check and fresh benchmark retry,
see [initial-identity fixes](INITIAL_IDENTITY_FIXES.md).

Implemented as an independent **Tigris, one-GH200** campaign. The numerical
operator, complete model, paired benchmark, admission, automatic production,
evaluation, reporting, status and explicit recovery are included. Local CPU
tests are not GH200 admission or evidence of an accuracy gain.

Specification: [GLOBALLY_COORDINATED_ATTENTION_PLAN.md](../part_ev_state_compare/GLOBALLY_COORDINATED_ATTENTION_PLAN.md).

For the Python-version fingerprint / short-summary failure, see
[COMPATIBILITY_RECOVERY.md](COMPATIBILITY_RECOVERY.md). Existing frozen jobs are
not rewritten by these fixes; the guide separates fresh transport preparation
from read-only evidence review/manual dispatch of already benchmarked campaigns.

## What is trained

| Arm | Parameters | Architecture |
| --- | ---: | --- |
| `control` | 2,327,462 | Unchanged full, noncompact LW State-EV |
| `transport` | 2,361,414 | Same model, coordinated attention in particle blocks 5–8 |

**State-EV remains in all eight blocks.** Only four attention weighting
operators change; the first four particle blocks and both class blocks remain
native. No selected relations, compact ranks, new losses or exposure changes.

Each modified block predicts positive head-specific sender capacities from
normalized entering particle states and their masked jet mean. Capacities sum
to the number of valid particles, with a 0.05 floor. Five attached log-domain
column updates encourage—but do not force—those capacities. A final row
normalization is mandatory. A learned per-head gate starts at 10% transport.

One packed QKV projection and one score matrix produce the actual native
softmax and transport alternative. Mixing is cast back to the **observed native
probability dtype**, followed by one original attention-dropout draw. Ordinary
values, EV and State-EV use the **same post-dropout tensor**. The original output
bias is added once. No ordinary attention is computed and then discarded.

The solver checkpoints pure two-head chunks, including every receiver in each
column reduction. Budget networks are checkpointed separately. Native State-EV
query-64 checkpointing is retained. No duals, attention maps or graph-connected
per-jet tensors are stored persistently. Native relation caches clear even on
exceptions; two forwards can precede backward safely.

Budget context, log capacities, solver and mixing use FP32. Four explicitly
named bias-free budget output linears use FP32; other eligible linears use
native FP16 autocast during training. Full evaluation uses FP32. FP64 is only
for independent mathematical tests. Master weights remain FP32.

## Queue benchmark → automatic production

Commit and push these files first. Then run **on Tigris**:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

TRANSPORT_ROOT="${PWD}/checkpoints/part_ev_transport/transport_$(date -u +%Y%m%dT%H%M%SZ)"
printf 'Campaign: %s\n' "${TRANSPORT_ROOT}"

bash sbatch/submit_part_ev_transport.sh \
  --mode plan --platform tigris --control-mode fresh \
  --output "${TRANSPORT_ROOT}"

bash sbatch/submit_part_ev_transport.sh \
  --mode pipeline --platform tigris --control-mode fresh \
  --output "${TRANSPORT_ROOT}" --reviewed

squeue --me -o '%.18i %.44j %.12T %.12l %R'
```

This explicitly authorizes **two fresh full trainings**, not just the new
candidate: matched one-GH200/native-BN LW State-EV and transport. Historical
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
bash sbatch/submit_part_ev_transport.sh \
  --mode dispatch --output "${TRANSPORT_ROOT}" --reviewed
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

- Actual-device FP64 oracle/budget-gradient/cross-row proofs, native AMP/FP32
  primitive and full-model parity, active gradients, irregular masks and
  1/2/3/17/65/97/128-particle boundaries.
- Sixteen successful actual Ranger updates (at most 32 attempts), a controlled
  scaler overflow with no parameter/Lookahead step, then a finite update.
- Exact immediate full-state restoration and seven-update reference/repeat/
  disk/resume-after-three trials, crossing Lookahead and validation; real ROOT
  train/validation cursor replay with RNG restored afterward.
- Twenty warmup and 4,200 real ROOT attempts in 1,000/1,000/1,000/1,000/200
  windows; attempt/skip/scale/Lookahead/LR history and sampled input multiplicity.
- Full-128-particle batch-512 training stress (10 warmup + 40), peak allocated
  memory below 90% of actual device capacity, reserved peak, process/loader
  high-water data and Slurm whole-job cgroup peak when exposed.
- 128k-event streaming FP32 validation; batch-512 full-length eval stress;
  batch-256 throughput (10 + 20) and batch-one latency (10 + 100).
- Complete checkpoint transfer/write/load and exact recovery; strict whole-model
  FP32 reload; actual 100k-file inference/prediction I/O; synthetic full-5M merge
  and metrics cost; bounded two-event/17-particle profiles of all new stages.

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
bash sbatch/submit_part_ev_transport.sh \
  --mode review --output "${TRANSPORT_ROOT}"

bash sbatch/submit_part_ev_transport.sh \
  --mode status --output "${TRANSPORT_ROOT}"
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
bash sbatch/submit_part_ev_transport.sh \
  --mode resume --arm transport --output "${TRANSPORT_ROOT}" --reviewed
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

All outputs live below `checkpoints/part_ev_transport/<new-name>/`. Source is a
committed Git snapshot with complete file hashes; workers import that snapshot,
not a later live checkout. Pulling subsequent changes cannot alter frozen jobs.
Dirty Python/shell/preprocessing files block freezing. Workers disable bytecode
writes and reject source/environment/native-attention/driver identity drift.

The native attention arithmetic fingerprint was audited against PyTorch's
packed need-weights path; actual helper/source hashes are recorded at preparation.
Actual GH200 numerical parity is still required. This is not permission to
ignore an unsupported future Torch implementation.

Initial owned allowance including benchmark and the shared 4-GiB reserve is
approximately **10.87 GiB fresh** or **8.44 GiB reuse**. Already owned output is
subtracted. Other campaigns' speculative reservations are advisory, not a hard
gate; genuinely insufficient free space still blocks. No cleanup is automatic.
Actual GPU-hours use scheduler allocations including retries, not just training
loop timers. Tiny profiler-visible FLOPs are not whole-corpus FLOPs.

## Local validation

```powershell
$evTransportTests = @(rg --files tests -g 'test_part_ev_transport_*.py')
.venv/Scripts/python.exe -m pytest @evTransportTests -q
```

On Bash, `python -m pytest tests/test_part_ev_transport_*.py -q` also works.
CUDA-specific tests are
skipped on a CPU developer machine; the queued benchmark enforces their
equivalent actual-device gates before production. Operational tests use fake
Slurm commands and temporary repositories, never real job submissions.
