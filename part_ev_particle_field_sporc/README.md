# Particle-field replacement on SPORC

**Cooperative shutdown integration (2026-12-14):** supplied diagnostic job
`22229821`, output `diagnostics/particle_field_loader_22227083_v2`, completed
two clean cycles on each A100 rank. Its cooperative mode matched the preserved
training prefixes from job `22227261` exactly and matched the failed benchmark's
GPU configuration. It performed zero model updates and opened no independent
test data. This supports the retirement mechanism; it neither identifies the
low-level SIGABRT cause nor admits production.

Fresh SPORC particle-field campaigns now use `loaders.py` for all continuous
benchmark, replay, model-restart and production streams. Active loading delegates
to the native dataset with the same public DataLoader settings, generator,
batching, sharding and worker seeds. Only final cleanup sets the stop event,
drains bounded outstanding prefetch through the raw iterator, observes every
worker's exhaustion, and invokes native shutdown. Those discarded batches enter
no model, metrics or committed cursor. Both rank-local training and root-only
validation loaders close on each rank's main thread through coordinated error
handling. Every worker must exit zero and the pin-memory thread must stop;
worker errors, excess draining and changed private generators still fail.

Raw benchmark evidence now includes both fresh stream-replay shutdowns, both
model-restart lifetimes, both arms' primary loaders and candidate replay timing.
Summary and the already-queued dispatcher independently reconstruct worker,
prefetch, generator, thread and rank ownership checks. Measured primary cleanup
must fit the existing shutdown allowance; runtime formulas and margins are not
reduced. A production cleanup failure leaves `loader_failure.json`, blocking
automatic completion/evaluation and re-entry even if the last checkpoint already
contains the full update budget. Its cause requires review; do not delete it to
bypass the gate. A clean coordinated stop still saves the existing complete
restart state before teardown and exits through the original recovery protocol.

The fresh-retry commands below explicitly request **one full measured training
allocation**, matching the scalar/vector and relational setup options. Admission
must fit the full million attempts, all checks, I/O and margins inside the live
and reviewed limits; it fails rather than shortening or splitting that request.
Actual requested minutes come from the benchmark, not a fixed 480-hour request.
The numerical/scientific recipe, aggregate ceiling, checkpoint cadence and
recovery rules are unchanged. Old frozen sources/campaigns remain untouched;
the diagnostic itself is never accepted as benchmark admission. Use fresh output
`particle_field_2a100_s101_cooperativefix1` after committing/pushing/pulling.
Full A100/NCCL benchmark, summary and dispatch admission remain pending.

Local integration verification: **172 passed, one unavailable Gloo-transport
skip**, 12 upstream warnings, in 438.26 seconds. Generated ROOT tests compare
20 complete native/cooperative batches per stream, private generators and parent
Torch RNG. A reduced CPU model's populated native/cooperative checkpoint payloads
match exactly, including Ranger, scaler, RNG, modes and both loader cursors;
both execute their uninterrupted/resumed validation-boundary checks. Full-model
CPU learning/continuation, malformed-cleanup rejection, durable failure blocking,
frozen source closure, read-only planning and idempotent full-walltime dispatch
also pass. The scientific configuration hash remains
`f1741fc9006790296a647376d1c709438caab44d2c682c439ca70bd3170cae5c`.
This local run does not exercise Linux SIGCHLD, CUDA pinning or actual NCCL;
the earlier A100 diagnostic does not replace a fresh integrated benchmark.
The combined command used the existing environment:

```powershell
.tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_particle_field_sporc_loaders.py `
  tests/test_part_ev_particle_field_single_allocation.py `
  tests/test_part_ev_particle_field_sporc_benchmark.py `
  tests/test_part_ev_particle_field_loader_diagnostic.py `
  tests/test_part_ev_particle_field_sporc_launcher.py `
  tests/test_part_ev_particle_field_sporc_continuation.py `
  tests/test_part_ev_particle_field_sporc_runtime.py `
  tests/test_part_ev_particle_field_sporc_wrappers.py `
  tests/test_part_ev_particle_field_sporc_distributed.py `
  tests/test_part_ev_particle_field_sporc_precision.py `
  tests/test_part_ev_particle_field_sporc_health.py `
  tests/test_part_ev_particle_field_sporc_gradient_fixtures.py
```

**Loader diagnostic follow-up (job 22227261):** `main_thread_close` failed
after 9m48s. Rank 1's replay-training worker returned exit code `-6` (SIGABRT)
from cleanup; rank 0's corresponding worker and both ranks' retained workers
exited zero, and the observed pin-memory threads stopped. The exact clean-exit
gate correctly rejected this. Moving cleanup to the main thread alone is
insufficient. No model/optimizer updates occurred. The supplied MaxRSS does not
establish an OOM cause. Keep the failed `particle_field_loader_22227083_v1`
directory and original benchmark unchanged.

The next isolated hypothesis at that stage was **cooperative iterator retirement**, available
as diagnostic mode `cooperative`. It reconstructs a diagnostic loader from the
same native iterable dataset and copies batch size, worker count, spawn context,
collation, pinning, persistence, prefetch, timeout, worker initialization,
ordering and the same private generator. Its wrapper delegates every active
sample to the native stream until cleanup explicitly sets a shared stop event.
The parent then drains outstanding prefetched batches through the original raw
iterator until every worker's exhaustion is acknowledged, and invokes the
existing native shutdown. Drained batches enter no model, metrics or logical
replay cursor. Drain count must fit the configured outstanding-prefetch window;
private generator state and logical counters/hashes must remain exact. Every
worker must still exit zero and every pin thread must stop. RuntimeErrors,
signals and incomplete exhaustion are never suppressed or marked successful.

This tests quiescence before shutdown using the
[PyTorch iterable-worker exhaustion protocol](https://github.com/pytorch/pytorch/blob/main/torch/utils/data/_utils/worker.py).
It does not establish the low-level cause of SIGABRT or prove a production fix.
**At diagnostic creation, production loading, replay and training were left
unchanged.** Its wrapper exists in the frozen diagnostic worker; the subsequently
qualified integration is described above. Both complete native replay cycles
and retained primary streams are preserved. Selected training-prefix hashes,
consumed count and private-generator hash must match the failed v1 records on
both ranks. Fresh cycles must also match each other for train and validation.
The old diagnostic's payload manifest/source and event-file hashes are bound
into the fresh request and rechecked by the worker; incomplete baseline evidence
blocks submission. Replay/retirement exceptions also produce separate per-rank
failure JSON, alongside the existing event log and stderr.

This new diagnostic requests **45 minutes**, since v1 spent almost ten minutes
before validation replay or the second cycle. Original modes retain their
15-minute requests. Two A100s, eight CPUs and 128G memory are unchanged; this
standalone request does not change any production resource policy. The existing
interpreter/environment and frozen train/validation inputs are reused, with
zero model updates and no independent-test access. The subsequent A100 outcome
is recorded above; full benchmark admission remains pending.

Historical v2 diagnostic invocation (already completed as `22229821`; retain
these outputs rather than resubmitting into v2):

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/submit_part_ev_particle_field_loader_diagnostic.py \
  --campaign checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_logpathfix1 \
  --output diagnostics/particle_field_loader_22227083_v2 \
  --mode cooperative \
  --baseline diagnostics/particle_field_loader_22227083_v1 --submit
# After completion:
cat diagnostics/particle_field_loader_22227083_v2/report.json
```

If it fails, read `rank_*_failure.json`, `rank_*_events.jsonl` and Slurm stderr
from v2. Neither mode can admit or submit production. Any eventual production
correction still requires full value/stream/restart verification and fresh
benchmark, summary and independent queued-dispatch admission.

Local verification passed **41 tests** in 259.01 seconds (eight upstream
warnings): `python -B -m pytest -q
tests/test_part_ev_particle_field_loader_diagnostic.py
tests/test_part_ev_particle_field_sporc_benchmark.py`. Generated ROOT tests use
real spawned workers and compare 20 complete native/cooperative batches for
both train and validation, private generators and parent Torch RNG. They cover
two fresh cycles, all three cleanup modes, strict worker-error/exhaustion/drain
rejection, baseline integrity, frozen requests and continuation regressions.
These Windows/CPU results do not exercise Linux SIGCHLD, CUDA pinning or NCCL;
they do not establish that the observed A100 abort is resolved.

**Loader teardown investigation (job 22227083):** this `logpathfix1` benchmark
failed in `replay_timing`, while the root's background validation-replay cleanup
was running. Both 4,200-update timing workloads and the candidate stress/finite
reader work had run; the candidate record had not returned. This is an incomplete
engineering benchmark, not a scientific training result. The supplied accounting
reports about 98.8 GiB MaxRSS against 128G; that does not identify the abort's cause
or establish the allocation's aggregate peak. An
[upstream explicit-shutdown crash report](https://github.com/Lightning-AI/pytorch-lightning/issues/21703)
has similar symptoms, but does not establish the same cause here. Worker errors
must not be suppressed.

A historical isolated loader diagnostic tested cleanup ownership without
changing production code. It authenticates the failed frozen source,
environment and prepared train/validation inventory; creates the native spawned,
persistent, pinned loaders (train 256/one worker per rank, validation 512/two
workers on root); and repeats the 20/64/128/64 replay batches twice. Equivalent
primary streams stay alive during replay. Selected input fingerprints and private
generator hashes must match across fresh cycles. Every closed worker must have a
zero exit code and the pin-memory thread must stop. Per-rank event JSONL is flushed
before cleanup so a failure retains its location.

The default `main_thread_close` probe closes the validation replay loader on the
rank's main thread through coordinated `all_call`; `--mode original` retains the
existing background `root_call` cleanup for comparison. Neither mode changes
worker counts, pinning, spawn, sampling, preprocessing or seeds. The probe runs
no model updates and opens approved train/validation payloads only. It cannot
reproduce the full model's memory pressure or prove that a timing-dependent race
is absent. A passing diagnostic does not pass production admission: any eventual
correction still needs a fresh complete benchmark, summary and queued dispatcher.
Existing campaigns and jobs remain unchanged.

Local verification: `python -B -m pytest -q
tests/test_part_ev_particle_field_loader_diagnostic.py
tests/test_part_ev_particle_field_sporc_benchmark.py` passed **28 tests** in
116.32 seconds (five upstream warnings). Both cleanup modes use real spawned
workers and generated ROOT fixtures with reduced local replay counts. These
Windows/CPU results do not exercise Linux SIGCHLD, CUDA pinning or NCCL.

Original main-thread diagnostic invocation (executed as failed job 22227261;
preserve v1 rather than resubmitting it):

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/submit_part_ev_particle_field_loader_diagnostic.py \
  --campaign checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_logpathfix1 \
  --output diagnostics/particle_field_loader_22227083_v1 \
  --mode main_thread_close --submit
# After completion:
cat diagnostics/particle_field_loader_22227083_v1/report.json
```

Omit `--submit` for a read-only preview. Use fresh diagnostic output; an unknown
submission acknowledgement remains recorded and must not be blindly retried.
If no report is produced, inspect `rank_*_events.jsonl` and `diagnostic_*.err` in
that directory. This command has no automatic production path.

**Shared autograd observer correction:** scalar/vector job 22226985 confirmed
the same lost Python-context pattern as the relational diagnostic: actual
backward GEMMs were labelled forward and checkpoint sensitive records were
missing. The field observers share this pattern; a real full-model CPU backward
with cleared ContextVars reproduced the exact missing-backward gate while all
227 gradients were present. Both base and SPORC field observers now identify
actual autograd nodes as backward work, with explicit recomputation taking
precedence. Checkpoint contexts capture the precision recorder during forward
and restore it temporarily on the recomputing thread. Missing node support,
backward GEMMs, mixed/sensitive precision or recomputation evidence still fail.
All dtype/shape/DDP-bucket limits and numerical requirements are unchanged.

The shared short diagnostic can check both existing disposable timing arms on
two actual A100s. It authenticates the failed frozen source/environment, keeps
original evidence and separately executes updated observer files on fresh
models with matching initializer/input hashes. The diagnostic requests 15
minutes for four synthetic attempts per rank. It cannot admit or submit
production; no ROOT/checkpoint/prediction payloads are opened/saved. Actual
optimizer-update counts and both traces are reported. No architecture, tensor
computation, gradients, checkpoint regions, recipe or resource/recovery policy
changes. An already-queued `logpathfix1` pipeline retains its old observers;
no existing campaign or job is modified by installing this correction.

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/submit_part_ev_sporc_observer_diagnostic.py \
  --family particle_field \
  --campaign checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_gradfix1 \
  --output diagnostics/particle_field_observer_22226926_v1 --submit
# After the diagnostic job completes:
cat diagnostics/particle_field_observer_22226926_v1/report.json
```

Omit `--submit` for a read-only preview. Use fresh diagnostic output; uncertain
submission acknowledgement blocks automatic retries. Actual A100 verification
is pending. A successful diagnostic concerns only the observer and does not
replace any full benchmark/summary/queued-dispatch admission. Full retries
require fresh source/outputs after old pipeline jobs are terminal.

Combined local verification passed **795 tests with 4 availability skips**
in 1662.42 seconds; the focused observer run passed **48 tests**. Full-model
CPU cleared-context backward matches unaudited gradients, model/buffers,
Ranger/scaler state and RNG exactly for both candidate/control arms. Missing
phase evidence remains rejected and all precision-validator bodies are unchanged.
The exact command and evidence limits are recorded in the
[scalar/vector observer verification](../part_ev_scalar_vector_sporc/README.md).
Actual A100 observer verification and full production admission remain pending.

**Shared Slurm log-path correction:** scalar/vector benchmark 22226680
demonstrated that this installation's `sacct` retains the submitted
`logs/%x_%j.out` / `logs/%x_%j.err` patterns. This port shared the checker that
incorrectly required expanded filenames. Allocation identity and unknown-intent
reconciliation now accept only the exact canonical submitted patterns or their
exact job-name/job-ID expansions. Both unique submitted flags and every other
owner/command/dependency/state/exit/resource check remain mandatory; paths are
not wildcard-matched or normalized. Raw accounting paths are retained.
No architecture, numerical or training policy changes. Existing snapshots,
including any already-queued `gradfix1` pipeline, do not acquire live edits.
Leave them unchanged; a later retry with this correction requires a fresh
snapshot/output after the old jobs are terminal. It still needs the full
benchmark, summary and independent queued-dispatch admission.

**Gradient-fixture correction (job 22226727):** the distributed activity check
used generic fixtures with every `pf_points` entry zero. Local full-model
FP32 reproduction showed connected but exactly zero gradients for all twelve
`blocks.*.field.theta_I` tensors. Changing only the synthetic angular
coordinates to the existing particle-field fixture's distinct positions
activated all 227 parameter tensors.

The corrected gate retains both original zero-angle lengths (3 and 7) as
serial-versus-DDP value/gradient edge cases, and adds distinct-angle cases at
the same lengths. Only `pf_points` differs; features, four-vectors, masks and
labels remain identical. The distinct-angle cases must jointly activate all
227 tensors, including every imaginary filter. No parameter is exempted and
no norm threshold is substituted for nonzero gradients. Original FP32 forward
(`2e-5`, `2e-6`) and derivative (`2e-4`, `2e-5`) tolerances are unchanged.
Summary and dispatch reconstruct all four cases, their global/rank input
hashes and per-case activity unions. The fixture inventory is frozen in the
admission policy. Failures now name the inactive tensors.

The timing collector also records the runtime's `attempt` field once and
checks its clock, correcting the duplicate-key crash seen in the other ports.
Architecture, initialization, numerical policies, production data/recipe and
resource/continuation rules are unchanged. This is a disposable verification
correction, not a new scientific training. The old failed snapshots remain
unchanged. Queue a fresh pipeline such as `particle_field_2a100_s101_gradfix1`;
actual A100/NCCL admission is still required.

This is an independent, fresh seed-101 execution of the same 2,458,763-parameter
replacement model on **two same-node A100 GPUs**, launched from `sporcsubmit`.
It uses a separate source snapshot, checkpoint namespace and submission journal.
The Tigris implementation and existing campaigns are unchanged. No checkpoint
may move between the one-GH200 and two-A100 runs.

The architecture, inputs, preprocessing, CE-only objective, Ranger arithmetic,
learning-rate schedule, global batch 512, 1,000,000 attempted updates and fifty
1,280,000-event validation checks are retained. Each rank trains on 256 events,
with native disjoint file shards, one loader worker and independent native
trimming. Root alone uses the continuous validation stream at batch 512 with
two workers. Candidate RMS normalization is unchanged; only the disposable
State-EV reference timing arm converts BatchNorm to SyncBatchNorm.

Two-A100 execution is an explicitly requested platform adaptation. Rank-specific
streams, trimming, dropout and reduction arithmetic differ from one-GH200
execution. It is not a bitwise reproduction or a matched-hardware demonstration
of an architectural gain. Do not select the better platform score as a scientific
result or ensemble predictions. No extra full control training is submitted.
Independent test data remain sealed; final queued evaluation uses the locked
complete validation population and is labelled accordingly.

**S1 benchmark queue-ready software is complete:** **77 passed, one local
Gloo-transport skip**, in 80.09 seconds, with three upstream warnings. Actual
SPORC environment and A100/NCCL production admission remain pending.

The counts above describe the original S1 verification. The current approved
[forward v3 revision](../part_ev_particle_field/AMP_FORWARD_POLICY_REVIEW.md) adds prospective numerical
qualification and records its own local regression results. It requires a
fresh output directory and preparation; do not reuse a failed v1/v2 campaign.

## Readiness and admission

1. **Queue-ready software:** local mathematical, gradient, learning, checkpoint,
   transaction, source-closure and controller checks pass. A local CPU fixture
   does not supply A100 evidence. The Windows Torch wheel here advertises Gloo
   but cannot create a transport; the genuine two-process CPU test explicitly
   skips on that wheel. Actual two-rank gradient/overflow/restart gates remain
   mandatory in the queued NCCL benchmark.
2. **Submission preflight:** on SPORC, inspect the existing interpreter, committed
   source, storage and actual account/partition/resource feasibility. Scheduler
   `--test-only` checks initial requests; it cannot establish production speed.
3. **Production admission:** actual preparation and two-A100 benchmark must pass
   mathematical/active-route, AMP, DDP gradient, joint-overflow, learning,
   populated full-state restart, real train/validation replay, transient-memory,
   bounded-storage and measured full-budget runtime gates. Summary and the
   already-queued dispatcher independently reconstruct raw evidence and owned
   completed Slurm accounting. Missing or failed evidence blocks production.
4. **Evaluation eligibility:** authenticate all 1,000,000 attempted updates,
   fifty committed checks, full two-rank Ranger/RNG continuation state and the
   first maximum-accuracy selected checkpoint. The `complete` job blocks
   evaluation for incomplete or forged runs.
5. **Reporting:** authenticate all fifty finite validation files, 5,000,000
   predictions, sidecar/checkpoint identities and metric reduction before
   publishing completed reports. Gate rejection tests run before production;
   satisfying the actual completion gates happens only after their workloads.

## Queue from sporcsubmit

First commit/push the new SPORC package, its two scripts, two shell wrappers and
tests, then pull that commit into `/home/ryreu/atlas/Fresh_check` on SPORC.
Relevant dirty or missing source is rejected; do not copy files into a running
campaign. Use the existing environment; no installation or environment changes
are required or performed by the launcher.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
pf_sporc_python=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
"$pf_sporc_python" scripts/submit_part_ev_particle_field_sporc.py \
  --mode plan --platform sporc \
  --single-training-allocation --allocation-hours 480 \
  --output checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_cooperativefix1
"$pf_sporc_python" scripts/submit_part_ev_particle_field_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --single-training-allocation --allocation-hours 480 \
  --output checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_cooperativefix1
```

Defaults: account `reu-aisocial`, partition `tier3`, existing interpreter
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`, JetClass root
`/home/ryreu/atlas/datasets/JetClass`. GPU jobs request 8 CPUs and 128 GiB host
memory; benchmark/training request two A100s, finite evaluation requests one.
Preflight must verify these against the actual installation and account.

The initial command queues `prepare -> benchmark -> summary -> dispatch`.
After admission, dispatch automatically submits exactly one candidate training
trajectory (one full measured allocation with the commands above), then
`complete -> evaluate -> report`. A second dispatch command is unnecessary.
The native reference is a disposable benchmark arm, not another full training.

`--allocation-hours 480` is a reviewed per-job ceiling, further limited by the
live partition/account/QoS. With `--single-training-allocation`, no segmented
fallback is permitted. The separate aggregate ceiling remains 480 projected
training wall-hours with two allocated GPUs. If the full schedule cannot fit,
admission fails. For compatibility, omitting the explicit single-allocation
option retains the original 120-hour default and bounded-chain planner; existing
frozen launches are not rewritten. Use the explicit options above for this retry.

## Progress and recovery

```bash
pf_sporc_python=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
"$pf_sporc_python" scripts/submit_part_ev_particle_field_sporc.py --mode status \
  --output checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_cooperativefix1
"$pf_sporc_python" scripts/submit_part_ev_particle_field_sporc.py --mode review \
  --output checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_cooperativefix1
# Only after an unexpected interruption, with all old chain jobs terminal:
"$pf_sporc_python" scripts/submit_part_ev_particle_field_sporc.py --mode resume --reviewed \
  --output checkpoints/part_ev_particle_field_sporc/particle_field_2a100_s101_cooperativefix1
```

Training commits a complete restart every 1,000 attempted updates, before and
after validation, and at safe coordinated stops. Two committed generations are
retained atomically. Each contains shared model/master weights, Ranger moments,
slow weights/cache/counters and both ranks' scaler, Python/NumPy/CPU/CUDA RNG,
module/trimmer modes, and private loader-generator state. Restart reconstructs
both streams to committed cursors before restoring model RNG. Replay makes no
optimizer updates; interrupted validation restarts from its committed boundary.

Planned checkpointed boundaries continue automatically through the admitted
chain. Hard kills, unexpected failure, maintenance, or external cancellation
require the reviewed resume command after old jobs are terminal. A hard kill
can lose the uncommitted tail since the last complete checkpoint. Source,
environment, checkpoint and full-budget identities are rechecked; recovery
cannot reset progress or add updates. Unknown scheduler acknowledgements are
recorded durably and require reconciliation, never a blind resubmission.

Reports are under `production/reports/report.json` and `report.md`. Logs,
checkpoints and storage are isolated beneath the new output directory. No SPORC
environment or remote admission has been verified merely by writing this code.

## Field-specific evidence and local verification

The port imports the exact twelve-block, 227-tensor field model and private
initializer. Independent mathematics, all-parameter FP32/AMP and CE comparisons,
checkpoint purity and active route probes remain mandatory on actual A100s.
Two-rank CE gradients are also compared with a serial global-batch reference.
A separate fresh-from-seed DDP learning repeat is required, in addition to the
populated twelve-update and actual ROOT train/validation continuation proofs.

Field health retains its original closed schema and tensor/discrete tolerances.
Per-rank paired diagnostics retain bounded raw threshold crossings; observation
differences cannot excuse model/moment/RNG/cursor failures. Precision audits
separate actual DDP logging-derived FP32 gradient buckets from activation arrays,
using exact bucket coverage and a closed flat-storage operator/size inventory.
Missing metadata fails admission; large activation broadcasts remain prohibited.
This execution accounting does not change gradients or the FP16/FP32/FP64 policy.

Cached predictions authenticate actual arrays and sidecar event counts, shapes,
dtypes, file/data/source/checkpoint identity and precision. Final global metric
reduction uses this campaign's stop/deadline state in a fresh CPU process.

Local verification uses the existing Python 3.10/Torch 2.10 CPU/Weaver 0.4.17
environment. It exercises actual full-model learning/restoration, generated ROOT
streams and synthetic metric inputs, plus labelled fake Slurm/shell fixtures.
The first populated continuation test found a diagnostic scratch-variable
collision; that code was corrected rather than exempting the comparison.
The complete eight-file port suite passed 77 tests with one explicit Gloo skip.
This includes actual full-model CPU Ranger learning/fresh repeat/restoration,
generated-ROOT replay, immutable closure, completion/evaluation rejection,
fake-Slurm submission and local shell/precision/health checks. No synthetic
environment record is presented as executed two-GPU evidence.
Existing Tigris particle-field and scalar/vector SPORC regression checks passed
**89 tests with one CUDA-only skip**, in 86.45 seconds (two upstream warnings).
They cover model/gradient/learning behavior, launchers and metrics without
modifying those implementations. DDP bucket metadata collection is coordinated
before model work, so a rank's incompatible metadata fails both ranks together.
After that coordination change, the affected full learning, precision and frozen
closure tests were rerun: **3 passed**, in 22.79 seconds. The existing-regression
command was:

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_particle_field_launcher.py tests/test_part_ev_particle_field_model.py tests/test_part_ev_particle_field_metrics.py tests/test_part_ev_scalar_vector_sporc_launcher.py tests/test_part_ev_scalar_vector_sporc_runtime.py --basetemp=.tmp/particle-field-sporc-existing-regression
```

```powershell
$particleFieldSporcTests = rg --files tests -g 'test_part_ev_particle_field_sporc_*.py'
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q $particleFieldSporcTests --basetemp=.tmp/particle-field-sporc-verification
```

The explicitly declared two-rank storage allowance uses 4 GiB disposable proofs,
16 MiB extra rank metadata, bounded full-state/selection/chunk retention and the
existing 4 GiB free reserve. Only owned files can pay down storage obligations.
No dataset, dataset-wide fields or activations are copied. No jobs, remote
checks, environment changes or independent-test access were performed here.

For the forward-parity failure in benchmark 22224707, see the
[focused precision diagnostic](PRECISION_DIAGNOSTIC.md). Its separate launcher
prepares one A100 diagnostic using the original frozen source, records failures
without changing tolerances, and cannot dispatch or authorize production.

The subsequent [gradient-only AMP v2 review](../part_ev_particle_field/AMP_GRADIENT_ADMISSION_REVIEW.md)
records the approved per-tensor norm policy and raw-array reconstruction.
That v2 campaign's original forward failure remains blocking under its frozen
rules. Training precision is unchanged. Fresh authorities now use v3 as below;
existing v1/v2 campaigns are not migrated.

The next [forward-only rounded-operand diagnostic](FORWARD_DIAGNOSTIC.md) uses
the original frozen source, checks actual matching FP16 operands and block-local
propagation across sixteen fixed synthetic cases, and queues no production chain.

The subsequent [paired FP16-reduction check](REDUCTION_PAIR_DIAGNOSTIC.md) compares
both backend settings in one A100 diagnostic allocation, at identical kernel
operands and at whole-model level. It restores the original setting and does not
change or authorize production.

Fresh **v3** pipelines include the approved [per-jet forward norm and fresh numerical
qualification](../part_ev_particle_field/AMP_FORWARD_POLICY_REVIEW.md). Every jet
must pass `L2(AMP-reference) <= .002 + .002*L2(reference)`; strict FP32/FP64 and
CE-loss bounds remain elementwise. Both actual A100 ranks must independently
produce/reconstruct all sixteen fresh cases (seeds 2409/4291; lengths
1,2,3,7,17,65,97,128; seed-101 model), including FP64 references for lengths
1,2,3,7. Original elementwise AMP forward failures remain diagnostic evidence.
Summary and the already-queued dispatcher reopen the bound raw arrays and block
production on any missing/failed qualification. The original native reduction
switch remains True, without an override. No scientific recipe, precision,
resource, continuation or storage policy changes. Local CPU tests are software
verification; actual A100 qualification remains pending a fresh benchmark.
