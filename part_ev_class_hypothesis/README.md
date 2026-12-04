# Class-hypothesis relational readout on full LW State-EV

For the targeted post-forward BatchNorm check and fresh benchmark retry, see
[initial-identity fixes](../part_ev_transport/INITIAL_IDENTITY_FIXES.md).

Implemented for **Tigris, one GH200 per GPU job**. The model, local tests,
paired benchmark, evidence admission, reviewed automatic production controller,
full training/evaluation/reporting and explicit recovery are present. Actual
GH200 numerical, memory and speed admission remains to be run. Nothing here
claims an accuracy gain or an independent test result.

The live launcher now requests checkpoint-warning signals only for GPU compute
phases, not short CPU summaries. Already frozen jobs retain their original
settings. See [summary recovery](../part_ev_transport/COMPATIBILITY_RECOVERY.md)
before restarting any successful GPU benchmark.

The scientific specification is
[CLASS_HYPOTHESIS_REASONING_PLAN.md](../part_ev_state_compare/CLASS_HYPOTHESIS_REASONING_PLAN.md).
This is an independent campaign; no existing model, source snapshot, job,
environment or dataset is changed by installing/pulling these files.

## Model

| Arm | Parameters | Deployed computation |
| --- | ---: | --- |
| `control` | 2,327,462 | Unchanged noncompact all-eight LW State-EV |
| `hypothesis` | 2,826,662 | Same backbone plus the complete relational classifier |

Every class has two learned role queries, initialized from the original class
representation. Two shared 128-wide, eight-head decoder stages read final
particle states. Their actual second-stage attentions select **directed,
off-diagonal pair evidence separately for every class and head**. Pair features
reuse the existing last State-EV block's entering state/pair projections; they
are not reconstructed from final particle states.

The pure receiver-tiled, sender-first readout avoids class-expanded pair
tensors. It merges unnormalized numerators and masses before dividing by
`Z + 0.001`; this fixed reliability shrinkage is part of the model. A shared
776→128→1 scorer produces a centered ten-logit residual. Only its final matrix
starts at zero. No labels choose the forward path; no branch is skipped at
identity initialization. All head weights remain in deployed checkpoints.

The source-pinned last block runs its native attention/dropout/FFN once. An
extra stateless final pair-feature pass follows the decoder. It reuses explicit
graph-connected tensors, not hooks or retained per-jet caches. Native State-EV
checkpointing is retained; new pair tiles use non-reentrant checkpointing.

## Queue the benchmark and automatic production

First commit/push the new source files, then run this **on Tigris**. The source
freezer deliberately refuses uncommitted Python, shell or preprocessing changes.
The example explicitly requests **two fresh full trainings**: candidate and
matched native-BN LW State-EV control. It does not use the historical two-A100
SyncBatchNorm reference as a matched control.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

CH_ROOT="${PWD}/checkpoints/part_ev_class_hypothesis/hypothesis_$(date -u +%Y%m%dT%H%M%SZ)"
printf 'Campaign: %s\n' "${CH_ROOT}"

bash sbatch/submit_part_ev_class_hypothesis.sh \
  --mode plan --platform tigris --control-mode fresh \
  --output "${CH_ROOT}"

bash sbatch/submit_part_ev_class_hypothesis.sh \
  --mode pipeline --platform tigris --control-mode fresh \
  --output "${CH_ROOT}" --reviewed

squeue --me -o '%.18i %.42j %.12T %.12l %R'
```

Initial jobs: prepare → paired benchmark → summary → dispatch. The summary runs
after any benchmark outcome, but returns nonzero if evidence is absent or
invalid. Dispatch depends on a successful summary, rechecks admission and live
limits/storage, then automatically submits independent control/candidate
train→evaluate chains and a report after both evaluations. No human requeue is
needed after a genuine admission pass. There is no concurrency cap, screening
training, array or cross-cluster dependency.

`--mode benchmark` in place of `pipeline` queues only prepare/benchmark/summary.
It does not authorize production. To submit its admitted full runs later:

```bash
bash sbatch/submit_part_ev_class_hypothesis.sh \
  --mode dispatch --output "${CH_ROOT}" --reviewed
```

Repeated successful dispatch is idempotent. An incomplete or ambiguous
submission journal is **not** blindly retried; reconcile it with Slurm first.

## Reusing a completed native control

Both `plan` and fresh submissions require an explicit `--control-mode` choice.
There is no silent fallback to retraining if reuse fails.

Use `--control-mode reuse --control-run /absolute/completed/control/seed_101`
instead of `--control-mode fresh`. Planning marks reuse provisional. Preparation
audits the scoped native source/initialization/data/runtime/recipe identity,
fifty checks, completion, optimizer, selected whole checkpoint, all prediction
chunks and metrics, and native-control job/restart accounting. Dispatch rechecks
the resulting immutable artifact hashes. Reuse queues **one** full training.

Controls must have the versioned `native_control_identity.json` evidence emitted
by this pipeline, or a separately reviewed compatibility bridge. An older
completed run lacking that evidence is rejected; its files are never rewritten
to manufacture compatibility. Unrelated new methods/docs can differ, but native
model/loader/optimizer/preprocessing or environment differences cannot be ignored.
One genuinely compatible control can subsequently serve other new methods.
The disposable benchmark still times both architectures in reuse mode.

## Resources, coverage and admission

| Phase | Requested time | Resources |
| --- | --- | --- |
| Prepare | 2h | CPU only, 8 CPUs, 64 GiB |
| Paired benchmark | 5h30m | One GH200, 12 CPUs, 128 GiB; 5h internal deadline |
| Summary | 15m | CPU only, 2 CPUs, 4 GiB |
| Automatic dispatch | 30m | CPU only, 2 CPUs, 4 GiB |
| Each full training/evaluation | Measured after admission | One GH200, 12 CPUs, 128 GiB |
| Report | 1h | CPU only, 2 CPUs, 8 GiB |

Existing interpreter:
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`.
Existing data: `/home/ryreu/atlas/datasets/JetClass`. No installs or data copies.
Batch 512; two train/two validation workers; Torch/OMP/MKL four threads,
OpenBLAS one. Native BatchNorm; no DDP, SyncBN conversion or NCCL environment.
Workers preserve Slurm's visible GPU and reject the wrong device/platform.
The two validation workers are for the continuous training-time checks. Final
5M evaluation retains the existing **single-file, zero-reader-worker** helper
for exact resumable file coverage/order; a separate actual 100k-file timing
measures this path and its cold-start cost. It is not projected from the
two-worker stream alone. Neither arm changes this reader policy.

Each disposable architecture executes 20 warmup + **4,200 real ROOT attempts**
in five windows, ten + forty full-128-particle training updates, 128k streaming
FP32 validation, full-128 eval memory, deployed throughput and batch-one latency.
The benchmark also runs independent FP64 math/gradients, unchanged-native source
observation, active dense/checkpoint comparisons, sixteen successful actual
Ranger updates, controlled GradScaler overflow, seven-update complete restart
trials, and separate real ROOT train/validation cursor replay.

Observed precision includes native FP16, new FP16 projections, FP32 reductions
and the **named FP32 final scorer exception**. Strict whole-candidate reload,
GPU→CPU checkpoint transfer/write/read, 100k prediction NPZ I/O, synthetic 5M
merge/metric/rejection cost and bounded stage profiles are measured. No test
ROOT files are opened. Missing coverage, nonfinite state, ≥5% measured skips,
less than 10% allocated device-memory headroom or failed restoration blocks
production. No automatic smaller batch/truncation/tolerance substitution.

The controller recomputes recommendations from hashed raw arm records, slowest
valid training windows, fifty validations, checkpoint writes and measured
evaluation I/O/metrics, with 30% margin. Queue and replay time are additional.
Default reviewed ceilings are 480h train / 24h evaluate, subject to stricter
live partition/account/QoS validation via `sbatch --test-only`. Recommendations
are **never clamped** to fit a ceiling.

## Training, storage and recovery

Production starts fresh: seed 101, original full Ranger/Lookahead schedule,
1,000,000 attempted updates, fifty 1.28M-event checks at 20k intervals. LR first
decays at one-based attempt 700,001. There is no new loss, clipping, dropout,
warmup or early stopping. First maximum validation accuracy selects the whole
deployed model. Full balanced 5M validation follows; it overlaps selection and
is not an independent test. The independent 20M test remains closed.

Hard headroom is this campaign's remaining owned budget plus one 4-GiB reserve:
approximately **11.07 GiB fresh pair** or **8.65 GiB reused control** initially.
Only the 2-GiB benchmark budget plus reserve is needed in benchmark-only mode.
Other campaigns' speculative/stale/corrupt reservations are advisory. Actual
insufficient free space still blocks. Nothing is automatically deleted.

Atomic `last.pt` includes model/BN, full Ranger moments/cache/slow weights and
counter, scaler, native RNG/trimmer state, attempted/successful/skipped updates,
train/validation cursors, selection hashes and timers. Save every 1k attempts,
before/after validation and on a cooperative stop with 900s margin. Partial
attempts revert to the previous complete save. Resume replays raw batches
without model work, then restores saved RNG. Interrupted validation restarts
from its previous committed cursor. Incomplete training exits 75 and blocks
evaluation. No automatic segmented execution or unlimited retry chain.

```bash
# Evidence, recommendations and read-only progress (including next-check %):
bash sbatch/submit_part_ev_class_hypothesis.sh --mode review --output "${CH_ROOT}"
bash sbatch/submit_part_ev_class_hypothesis.sh --mode status --output "${CH_ROOT}"

# Explicit recovery, only after old arm/eval/report jobs are terminal:
bash sbatch/submit_part_ev_class_hypothesis.sh \
  --mode resume --arm hypothesis --output "${CH_ROOT}" --reviewed
```

Recovery authenticates the latest complete checkpoint, source/admission,
ownership, storage and terminal Slurm accounting. Unknown accounting or active
dependent jobs blocks it. It never cancels old jobs, resets partial training,
trains a reused control, switches platform or relaxes the scientific contract.

Reports include both learning curves, full accuracy/OVO/OVR AUC, all classwise
confusion and QCD working points/counts, rejection changes and counting
intervals/zero-background limits, inference/memory costs, skips and provenance.
Counting intervals do not include fitted signal-threshold uncertainty; paired
models share events. Scheduler GPU-hour accounting includes recorded retries
when available and is not inferred from throughput. Tiny profiler FLOPs are
partial, not whole-training FLOPs. Strong research claims still need matched
confirmation seeds/capacity controls and a separately reviewed final test.

## Local verification

```powershell
$chTests = @(rg --files tests -g 'test_part_ev_class_hypothesis_*.py')
& .venv/Scripts/python.exe -B -m pytest -q @chTests
```

Local CPU and fake-Slurm tests do not establish GH200 AMP parity, fit, speed,
Slurm availability or scientific benefit. Those remain actual-node gates in the
queued benchmark. No real jobs are submitted by these tests or this README.
