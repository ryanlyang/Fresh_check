# Coupled scalar/four-vector candidate on SPORC

**One full training allocation, explicitly requested 2026-12-14:**
`--single-training-allocation` requires the measured full million-attempt run
in one training allocation. Combine it with `--allocation-hours 480` for the
verified tier3 twenty-day ceiling; retain the existing aggregate 480-hour cost
ceiling. The actual request is the measured full-run cost with the unchanged
30% margin and shutdown allowance, not automatically twenty days. Live partition,
account/QoS and `--test-only` checks still apply. A run that cannot fit fails
admission; this mode never falls back to segmented training. Normal defaults
remain five-day caps with bounded continuation for other new campaigns.

The admitted `observerfix1` metadata reports about 450 hours across four jobs,
with fixed stops at 250k, 500k, 750k and 1M updates. Its seven production jobs
22227369--22227375 were reported pending with no production restart index.
A single allocation avoids planned continuation replay, but its cost must be
recomputed from freshly authenticated benchmark evidence. Editing only Slurm's
time limit would leave the fixed stops intact. Editing frozen launch/production
JSON would invalidate admission. This supported replacement therefore uses a
fresh output and reruns disposable preparation/benchmark/admission; the passed
old evidence remains intact. It does not authorize a second full training.

The new mode produces `train -> complete -> evaluate -> report`, with training's
attempt limit at 1,000,000 and no earlier planned update stops. It keeps native
checkpointing, complete Ranger/scaler/RNG/loader restoration, controlled shutdown
and reviewed recovery after an unexpected interruption. The 50 validation checks,
CE-only recipe, architecture, inputs, precision, tolerances, storage budgets and
all admission/completion/evaluation gates are unchanged. This flag is frozen at
initial submission and cannot be supplied to alter an existing frozen recovery.

After committing/pushing the changes and pulling on SPORC, first preview the
new proposal (read-only):

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/submit_part_ev_scalar_vector_sporc.py \
  --mode plan --platform sporc --single-training-allocation \
  --allocation-hours 480 --max-train-hours 480 \
  --output checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_singlealloc1
```

The cancellation helper defaults to a read-only preview; `--cancel` explicitly
holds/rechecks/cancels only the entire original production chain named below.
It authenticates frozen metadata and journaled requests, live ownership, names,
paths and pending/never-run state. Existing restart/completion metadata, recovery
journals, missing/changed targets or ambiguous results block the operation.
If a hold/cancel operation fails, it never releases holds or submits replacement
jobs automatically. Inspect its exact listed IDs before further action. Slurm's
[hold and release semantics](https://slurm.schedmd.com/scontrol.html) and
[explicit-ID cancellation](https://slurm.schedmd.com/scancel.html) underlie this
guarded operation. Other campaigns and the completed benchmark jobs are excluded.

Run the following only for that still-unstarted original chain. The `&&` ensures
the fresh pipeline is submitted only after cancellation is fully confirmed:

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/cancel_part_ev_scalar_vector_unstarted_chain.py \
  --campaign checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_observerfix1 \
  --expected-jobs 22227369 22227370 22227371 22227372 22227373 22227374 22227375 \
  --cancel && \
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/submit_part_ev_scalar_vector_sporc.py \
  --mode pipeline --platform sporc --reviewed --single-training-allocation \
  --allocation-hours 480 --max-train-hours 480 \
  --output checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_singlealloc1
```

Use a fresh output. These commands explicitly replace the pending chain; they
have not been run remotely by the local implementation/tests. The initial
pipeline still includes prepare, benchmark, summary and the dependent dispatcher.
Only passed admission can automatically queue its one candidate training job,
then full-completion/evaluation/reporting. Unexpected-stop recovery uses the
existing frozen `--mode resume --reviewed` route after all old chain jobs are
terminal, with this new output path. No weights or progress are reset on resume.

Local verification: **81 passed** in 127.63 seconds, with two upstream warnings.
The scheduling/transaction tests use explicitly synthetic Slurm replies; real
CPU model/Ranger/restart regressions also pass. Tests cover one full request,
unchanged margins/ceilings, refusal to split, frozen-policy recovery, source
compatibility and cancellation refusal for ownership/path/state/progress/race
or uncertain-accounting failures. No remote feasibility or job changes are
claimed. Command in the existing local test environment:

```text
python -B -m pytest -q tests/test_part_ev_scalar_vector_single_allocation.py tests/test_part_ev_scalar_vector_sporc_continuation.py tests/test_part_ev_scalar_vector_sporc_launcher.py tests/test_part_ev_scalar_vector_sporc_runtime.py
```

**Cancellation-reader follow-up:** the first replacement attempt stopped during
the initial read-only check, before any hold/cancel command. The supplied live
record for job 22227369 contains `Partition=tier3 AllocNode:Sid=...`; the original
word-only key parser incorrectly appended `AllocNode:Sid` to the partition value.
It also mishandled keys such as `CPUs/Task` and `ReqB:S:C:T`. The corrected parser
recognizes these boundaries, preserves the complete submitted argument list and
rejects duplicate fields. Exact identity, pending/never-run, ownership, paths and
progress checks remain mandatory. Errors now identify the job and mismatched
fields. The exact supplied record passes local parsing and submission-command
comparison with its accounting row. All seven accounting rows were pending with
zero elapsed time and zero restarts; no remote mutation is claimed by this fix.

The revised tests reproduce the real field order, including fields following
`SubmitLine`, and retain all rejection/race/uncertain-cancellation cases.
**64 tests passed** in 18.00 seconds across the single-allocation, continuation
and launcher suites. Commit/push/pull these reader/test/documentation updates,
then repeat the same guarded replacement commands above. The first failed
attempt did not submit the fresh `singlealloc1` pipeline.

**Autograd observer correction (job 22226985):** `logpathfix1` reached final
proof validation after recording all ten check families and both timing arms.
Both ranks' saved training/stress records label candidate GEMMs only as
`forward`/`recompute` and control GEMMs only as `forward`. Candidate sensitive
precision records contain only `forward`. The gate correctly rejects this
evidence with `No actual backward GEMMs observed`; it does not establish that
backpropagation was absent. The log-path correction below is retained.

This is the same observation failure confirmed by the relational diagnostic:
CUDA autograd workers do not necessarily inherit caller Python ContextVars.
The observer now uses the actual autograd node to identify backward work,
giving explicit checkpoint recomputation precedence. Checkpoint contexts capture
the precision recorder during forward and temporarily restore it during replay.
All phase, neural/sensitive dtype, backward and recomputation requirements remain
unchanged. Missing autograd-node support fails explicitly. The identical affected
field observers are corrected for future snapshots too. Only observation code
changes: architectures, initialization, graph/checkpoint regions, gradients,
precision, numerical policies, CE/Ranger exposure and resource/recovery rules
are unchanged. Existing snapshots/jobs retain their original code and verdicts.

Before another full pipeline, run the short diagnostic below after publishing
these changes. It freezes the two updated observer files beside the worker,
authenticates the failed source/environment, and uses its unchanged model and
runtime. Each of the two ranks runs original and fresh-updated attempts for
both existing disposable control/candidate arms: four synthetic attempts per
rank, one 15-minute two-A100 allocation, no full control training. Parameter
and input hashes must match between paired attempts. Original traces/errors
remain preserved; strict updated backward validation precedes optimizer steps.
No ROOT, checkpoint or prediction payloads are opened/saved. Reports include
actual optimizer-update counts and cannot admit or dispatch production.

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/submit_part_ev_sporc_observer_diagnostic.py \
  --family scalar_vector \
  --campaign checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_logpathfix1 \
  --output diagnostics/scalar_vector_observer_22226985_v1 --submit
# After the diagnostic job completes:
cat diagnostics/scalar_vector_observer_22226985_v1/report.json
```

Omit `--submit` for a read-only preview. Fresh diagnostic outputs are mandatory;
unknown submissions are durably recorded and never blindly retried. Actual
two-A100 verification remains pending. Even a passed diagnostic must be followed
by a fresh full benchmark/summary/independent queued-dispatch admission. Do not
change or manually admit the failed `logpathfix1` campaign. A future full retry
can use a fresh name such as `scalar_vector_2a100_s101_observerfix1`.

Local verification: **795 passed, 4 availability skips** in 1662.42 seconds
across both complete scalar/vector and particle-field suites, the new observer
and diagnostic suites, and the shared timing tests. The focused run passed
**48 tests**. Full-model CPU tests execute real backward in an empty Python
Context, then compare gradients, model/buffer state, complete Ranger/scaler
state and RNG exactly against an unaudited step for both candidate/control
arms. Real-thread exception cleanup, isolated updated bundles, frozen source,
unknown-submission durability and missing-evidence rejection tests pass.
All three existing precision-validator bodies are unchanged. These results
are software verification, not executed A100/NCCL admission. Command:

```powershell
$observerSuites = rg --files tests -g 'test_part_ev_scalar_vector*.py' -g 'test_part_ev_particle_field*.py'
& .tmp/regression-py310/Scripts/python.exe -B -m pytest $observerSuites tests/test_part_ev_sporc_autograd_observers.py tests/test_part_ev_sporc_observer_diagnostic.py tests/test_part_ev_sporc_timing_records.py -q --disable-warnings --maxfail=3
```

**Slurm log-path correction (job 22226680):** the `timingfix1` benchmark
recorded all ten correctness-check families and both timing arms, then failed
the live allocation-identity audit with `Actual allocation output paths changed`.
The supplied `sacct` record preserves the exact submitted
`logs/%x_%j.out` / `logs/%x_%j.err` patterns; the checker had required expanded
job-name/job-ID filenames. Recorded checks are not a completed admission.

Allocation identity and unknown-intent reconciliation now accept only each
exact canonical submitted pattern or its exact expansion for the authenticated
job name and ID. Both unique submitted log flags must still match this
campaign's canonical patterns. There is no wildcard matching, partial expansion
or path normalization. Raw accounting paths remain in the identity evidence;
all owner, command, dependency, state, exit and resource gates remain intact.
The identical correction is included in the particle-field and relational
SPORC ports. Scientific designs, numerical policies and resource/continuation
rules are unchanged.

Existing snapshots and their failed verdicts remain unchanged. This is local
software verification, not remote admission. After publishing the correction,
use a fresh full pipeline such as `scalar_vector_2a100_s101_logpathfix1`; do not
modify or manually admit the failed `timingfix1` campaign. That name describes the earlier log-path revision;
the future queue example below uses a fresh observer-fix directory.

**Timing-record correction (job 22225220):** the restart-v3 benchmark reached
timing after recording the earlier probe families, then stopped because its
runtime already supplied `attempt` and the timing collector added it again.
The collector now records that field once and rejects a missing/contradictory
clock. No numerical, restart or production-admission requirement changed.
A fresh source snapshot and full benchmark are required; the failed frozen
campaign remains failed. Use a fresh output, such as
`scalar_vector_2a100_s101_timingfix1`, for that earlier revision. The later
log-path correction above requires another fresh snapshot.

**Observed S3 failure:** benchmark job 22222490 failed an independent numerical
comparison at AMP-gradient tolerances on both ranks. Production is not admitted
for that campaign. See [the diagnosis and read-only reproducer](NUMERICAL_PARITY_DIAGNOSIS.md).
That frozen campaign keeps its original numerical rule. The user-approved
[AMP-gradient revision](AMP_GRADIENT_ADMISSION_REVIEW.md) is implemented for
fresh version-2 campaigns: separate per-tensor and packed Q/K/V norm checks
against actual FP32 and independent FP64 gradients, retaining old elementwise
failures. Summary and dispatch reopen bound raw arrays independently. All
other checks, including forward bounds, remain blocking. Local software
verification is not a passed A100 admission; a fresh full benchmark is required.

**Version-3 restart revision:** job 22224410 reached the restart probe, then
failed `Settled DDP restart skipped`. The user-approved
[restart policy](RESTART_SKIP_ADMISSION_REVIEW.md) now verifies 12 successful
updates within 64 attempted updates per disposable trial, with the split after
three successes. Every native skip must preserve model/Ranger state exactly;
all four paths must match skip/scaler/RNG histories and retain the original
numerical bounds. Summary and dispatch reconstruct full raw state packets.
Old version-2 campaigns retain their original failed verdict. Actual revised
two-A100 admission remains pending.

Local implementation verification: **326 passed / 2 skipped** in the combined
scalar/vector suite, followed by **11 passed / 1 skipped** for final packet
guards and **1 passed** for stop handling. Full commands, evidence limits and
the unchanged scientific baseline are recorded in the
[restart verification record](RESTART_SKIP_ADMISSION_REVIEW.md#local-implementation-verification-december-13-2026).

This is an independent, fresh seed-101 execution of the same 2,472,074-parameter
replacement model on **two same-node A100 GPUs**, launched from `sporcsubmit`.
It uses a separate source snapshot, checkpoint namespace and submission journal.
The Tigris architecture and all existing campaigns are unchanged. No checkpoint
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
evsv_sporc_python=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
"$evsv_sporc_python" scripts/submit_part_ev_scalar_vector_sporc.py \
  --mode plan --platform sporc \
  --output checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_observerfix1
"$evsv_sporc_python" scripts/submit_part_ev_scalar_vector_sporc.py \
  --mode pipeline --platform sporc --reviewed --allocation-hours 120 \
  --output checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_observerfix1
```

Defaults: account `reu-aisocial`, partition `tier3`, existing interpreter
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`, JetClass root
`/home/ryreu/atlas/datasets/JetClass`. GPU jobs request 8 CPUs and 128 GiB host
memory; benchmark/training request two A100s, finite evaluation requests one.
Preflight must verify these against the actual installation and account.

The initial command queues `prepare -> benchmark -> summary -> dispatch`.
After admission, dispatch automatically submits exactly one candidate training
trajectory (one allocation or its measured bounded continuation chain), then
`complete -> evaluate -> report`. A second dispatch command is unnecessary.
The native reference is a disposable benchmark arm, not another full training.

`--allocation-hours 120` caps each job at five days. Measured requests can be
shorter; work is never truncated to fit. The separate default aggregate training
ceiling is 480 projected training wall-hours with two allocated GPUs. If measured full training, replay, checkpoint and safety
costs cannot fit the authorized ceiling and bounded chain, admission fails.

## Progress and recovery

```bash
evsv_sporc_python=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
"$evsv_sporc_python" scripts/submit_part_ev_scalar_vector_sporc.py --mode status \
  --output checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_observerfix1
"$evsv_sporc_python" scripts/submit_part_ev_scalar_vector_sporc.py --mode review \
  --output checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_observerfix1
# Only after an unexpected interruption, with all old chain jobs terminal:
"$evsv_sporc_python" scripts/submit_part_ev_scalar_vector_sporc.py --mode resume --reviewed \
  --output checkpoints/part_ev_scalar_vector_sporc/scalar_vector_2a100_s101_observerfix1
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
