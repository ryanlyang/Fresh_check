# Relational graph-template matching on SPORC: two A100s

**One full training allocation (2026-12-14):** the new
`--single-training-allocation` option requires dispatch to submit one training
job covering all 1,000,000 attempted updates. Use `--allocation-hours 480`
with the existing `--max-train-hours 480` ceiling. The actual request is the
complete benchmark recommendation in minutes, including the unchanged 30%
margin and shutdown allowance; 480 hours is a ceiling, not an automatic request.
The supplied tier3 metadata reports a 20-day maximum. The launcher resolves the
live limit and summary/dispatch still verify actual measured feasibility,
account/QoS, storage and scheduler test-only admission. No complete relational
benchmark has yet established that this candidate fits that limit.

Single-allocation admission fails if the full run cannot fit. It never falls
back to shorter segments, clamps a measured request or increases the reviewed
aggregate cost ceiling. The frozen launch records the boolean choice; both
summary and the already-queued dispatcher independently reconstruct it from
raw evidence. A valid single request must have one allocation and update
boundaries `[0,1000000]`. Dispatch still queues exactly one candidate trajectory,
followed by full completion, evaluation and reporting. Failed or missing
benchmark evidence remains blocking.

This changes allocation planning only. Model/CE/Ranger/LR, batch/exposure/checks,
precision, tolerances, input information and scientific controls are unchanged.
Full-state checkpoints, the existing 15-minute warning and reviewed terminal-job
recovery remain available if the job stops early. Planned intermediate update
stops disappear in this mode. Defaults without the new option retain five-day
caps and bounded continuation. Existing frozen campaigns and jobs are unchanged;
the choice must be made for a fresh initial pipeline, not by editing its launch
JSON or adding the flag to recovery. After committing/pushing and pulling:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --single-training-allocation \
  --allocation-hours 480 --max-train-hours 480 \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_stressinput_singlealloc1
```

This includes preparation, benchmark, summary and dependent dispatch; a second
manual dispatch command is unnecessary. `--mode plan` with the same flags
provides a read-only preview. Local scheduling tests are metadata/controller
fixtures, not GPU performance or production-admission evidence.

Verification: **22 new single-allocation tests passed**, plus **53 existing
continuation, launcher and admission tests passed**. Coverage includes the full
requested walltime and update boundary, unchanged margin/validation-commit
allowance, infeasible cost/live limits, malformed or segmented authority,
legacy launches, frozen recovery choices, summary reconstruction after raw
validation, initial dependent dispatch, exactly one training root and duplicate
submission prevention.

```text
python -B -m pytest -q tests/test_part_ev_relational_single_allocation.py tests/test_part_ev_relational_template_sporc_continuation.py tests/test_part_ev_relational_template_sporc_launcher.py tests/test_part_ev_relational_template_sporc_admission.py
```

**Native stress-input correction (job 22227314):** `stressfix1` contains the
rank-consistent activation fix below and passed the exact snapshot immediately
before the pathological cases. Both timing arms completed their 4,200 measured
training attempts and ordinary stress; the candidate then failed in the first
`seam_tails` forward with `Invalid processed detector views`. That combined
guard also checks native hidden features. Local full-model reproduction finds
finite processed detector inputs but nonfinite retained-backbone hidden/context
features, before matching. This is incomplete disposable benchmark evidence,
not production training or an architecture-performance result. The separate
loader termination warnings do not establish the cause of this explicit error.

The old synthetic input changed **energy alone**: some jets had zero energy
with nonzero momentum, and others used energies through `1e30`. The pinned
native rapidity formula can then take a logarithm outside its domain; native
FP32 pair-mass squares can overflow. These defects reproduce separately in the
actual Weaver pair-feature function, despite finite public input numbers.

The shared disposable fixture now sets **all four components** to zero for its
zero-energy jets and scales complete timelike four-vectors to energies from
`1e-12` through `1e6`. This is an explicit correction to the positive fixture's
domain and upper endpoint; it preserves direction/velocity ratios and leaves
the ordinary-energy third of jets intact. Even a pair of maximum-energy inputs
has a squared energy at most `4e12`, well within FP32 range. Angular seam
crossings, eta tails, exact bounded tracking endpoints, all four cases, global
512/max-128 shapes, 10 settling/40 measured attempts, active-head overrides,
exact restoration, precision and numerical-health requirements remain in force.
Case names are now logged before execution.

Regression tests retain each original malformed input as a **negative** case:
the actual full model must still reject it before backward/Ranger, preserving
parameters, optimizer and scaler state and clearing transient caches. Training
BatchNorm buffers can already have observed that rejected forward; this does
not promise buffer rollback. All four corrected positive cases must complete
actual CE/backward/Ranger on full models with six jets and 128 constituents,
finite gradients and an active matching head. These CPU checks do not certify
global-512 A100 AMP execution, which remains a mandatory fresh benchmark gate.

This helper is shared by future Tigris and SPORC benchmarks. It does not alter
production preprocessing or sanitize real data. Architectures, initialization,
gradient flow, training recipe, numerical tolerances, resource/continuation
policies and completion/evaluation gates are unchanged. Existing frozen
campaigns and jobs remain untouched. Use fresh source and an output such as
`relational_2a100_s101_stressinputfix1`; no failed campaign authorizes training.

Local verification: **69 passed, 2 actual-A100/NCCL availability skips**, in
227.94 seconds (27 upstream warnings). The seven new stress-input checks cover
the corrected domain, all four full-length positive backward cases and both
original negative cases. Combined coverage also includes generated-ROOT stream
replay/continuation, the isolated synthetic 5M metric reducer, exact activation,
populated checkpoint I/O, transaction/admission rejection and timing records:

```text
python -B -m pytest -q tests/test_part_ev_relational_stress_inputs.py tests/test_part_ev_relational_stress_activation.py tests/test_part_ev_relational_template_benchmark.py tests/test_part_ev_relational_template_sporc_benchmark.py tests/test_part_ev_relational_template_sporc_admission.py tests/test_part_ev_relational_template_sporc_distributed.py tests/test_part_ev_sporc_timing_records.py
```

**Stress-fixture correction (job 22227071):** the `observerfix1` traceback
reached the save immediately before the first pathological stress. The control
arm had returned; candidate training timing (20 warmup plus 4,200 measured
attempts), checkpoint-I/O round trips, validation timing and ordinary stress
(10 warmup plus 40 measured attempts) had run. The exact replica gate then
rejected shared model/Ranger/canonical state. This is incomplete benchmark
evidence, not a production training or architecture-performance result.

The disposable `V.activate` helper randomly rewrites eight State-EV output
tensors and eight relational-head tensors. Calling it after startup RNG has
become `101 + rank` assigns different weights to the two existing replicas;
ordinary shared gradient updates do not repair that starting disagreement.
Local reproduction starts with identical full models and obtains differences
in exactly those 16 tensors immediately after the old activation, without any
training update. This establishes a benchmark-fixture defect consistent with
the observed failure location; the failed run did not record per-component
replica differences.

Only this port's ordinary stress setup changes. `activate_stress` first runs
the existing exact shared-state snapshot check, then calls the same activation
function with common seed 101 inside a temporary CPU/current-GPU RNG fork.
Both ranks therefore draw the same disposable stress weights. The fork restores
their distinct incoming RNG streams; it does not reset production or subsequent
dropout streams. A second exact shared-state snapshot must agree, and Ranger,
canonical counters, every rank's RNG/modes/scaler and stored health must match
the pre-activation values exactly. An existing mismatch is rejected before any
weights can be rewritten. Raw arm records retain the activation evidence.

This changes the random realization of the already-planned disposable stress
override. It does not change the candidate's fresh initialization, architecture,
equations, gradient flow, precision, numerical tolerances, production recipe,
resource/recovery policies or completion/evaluation requirements. The original
replica gate remains unchanged. Scalar/vector and particle-field stress
activation helpers are no-ops and are unaffected. Existing snapshots, campaigns
and jobs remain untouched; a retry requires fresh source and output, such as
`relational_2a100_s101_stressfix1`.

Focused local verification passed **9 tests** in 48.82 seconds. Real full CPU
models and populated Ranger state verify the original defect, both corrected
arms, exact RNG/state preservation, exception cleanup and rejection before/after
activation. Two CPU replicas remain exactly equal through 50 genuine updates
with explicitly averaged gradients, crossing eight Lookahead boundaries. These
small-input local tests do not certify NCCL/CUDA. A separate optional two-A100
test exercises the old rejection, corrected activation, 50 actual DDP attempts
and exact shared snapshot/restoration. Job 22227314 subsequently passed the
actual pre-pathological exact snapshot, then reached the different input defect
described above. The fresh complete benchmark, summary and independently queued
dispatcher still must pass before production.

Combined targeted regression passed **76 tests, with 2 actual-A100/NCCL
availability skips**, in 213.67 seconds (21 upstream warnings). It includes
generated-ROOT continuation, complete Ranger restart, admission rejection and
the shared timing collector. Command in the existing local test environment:

```text
python -B -m pytest -q tests/test_part_ev_relational_stress_activation.py tests/test_part_ev_relational_template_sporc_benchmark.py tests/test_part_ev_relational_template_sporc_runtime.py tests/test_part_ev_relational_template_sporc_distributed.py tests/test_part_ev_relational_template_sporc_admission.py tests/test_part_ev_sporc_timing_records.py
```

**Autograd observer follow-up (diagnostic 22226853):** the old audit rejected
an ordinary one-element FP32 scalar (`shape=[]`, `aten.full.default`) on both
ranks. This confirms the structural-metadata correction below. Collection
completed, but updated validation of that old trace failed: no GEMM was labelled
`backward`, recomputation GEMMs were present, and all sensitive-operation records
were labelled `forward`. The old audit reached its final validation; it did not
stop the autograd graph at the scalar allocation. No optimizer updates occurred.

The SPORC observer now identifies actual autograd nodes as backward work, with
explicit relational checkpoint recomputation taking precedence. The shared
checkpoint observation helper captures the precision recorder when its context
is created during forward, then restores it temporarily on the recomputing
thread. Nested contexts and exceptions restore the receiving thread's prior
values. This changes observation only: equations, checkpoint regions, tensor
values, gradients, precision, health counting and numerical gates are unchanged.
Missing backward GEMMs or sensitive recomputation still fail admission.

The revised diagnostic preserves one old-snapshot attempt and its original
trace/offline verdict, then performs a separate fresh-seed-101 attempt with only
the three updated observer files. Model/data/optimizer code remains from the
original snapshot. Updated checkpoint observer factories are bound to that
snapshot's ContextVars only for this isolated attempt and restored afterward.
Both initial parameter and synthetic-input hashes must match. Reports retain
both traces, errors and actual optimizer-update counts. The same 15-minute
two-A100 job requests two disposable attempts; no production or full control
is queued.
The new diagnostic schema is `relational_shape_diagnostic_v2`; the existing
`relational_shape_22226692_v2` output remains untouched. Use fresh output `v3`
below after publishing the changes. Local CPU evidence does not supply A100
admission, and neither diagnostic completion nor its updated audit can dispatch
production. A later full fresh pipeline must still pass all admission gates.

Local verification: **367 passed, 2 hardware-dependent skips** in 593.07 seconds
across the relational model/port suites and both observer diagnostic suites.
The focused first run passed **62 tests**. The new full-model CPU test clears
Python ContextVars during real backward and compares gradients, model/buffer
state, full Ranger/scaler state and RNG exactly against an unaudited step.
Real thread/context exception tests, absent-evidence rejections and an isolated
updated-observer bundle test also pass. These are local software checks, not
executed A100/NCCL admission. The combined verification command was:

```powershell
$relationalTests = rg --files tests -g 'test_part_ev_relational_template*.py'
& .tmp/regression-py310/Scripts/python.exe -B -m pytest $relationalTests tests/test_part_ev_relational_autograd_observers.py tests/test_part_ev_relational_shape_diagnostic.py -q --disable-warnings --maxfail=3
```

**Shared Slurm log-path correction:** scalar/vector benchmark 22226680
demonstrated that this installation's `sacct` retains the submitted
`logs/%x_%j.out` / `logs/%x_%j.err` patterns. This port shared the checker that
incorrectly required expanded filenames. Allocation identity and unknown-intent
reconciliation now accept only the exact canonical submitted patterns or their
exact job-name/job-ID expansions. Both unique submitted flags and every other
owner/command/dependency/state/exit/resource check remain mandatory; paths are
not wildcard-matched or normalized. Raw accounting paths are retained.
No architecture, numerical, resource or training policy changes. Existing
snapshots, campaigns and diagnostics remain unchanged. This correction does
not resolve or admit the earlier shape-audit failure described below. A later
full pipeline must freeze fresh source and pass every actual benchmark,
summary and independent queued-dispatch gate.

**Allocation-metadata follow-up (job 22226692):** the first audited learning
attempt stopped with `Malformed relational allocation witness`. The traceback
did not retain the rejected record; diagnostic 22226853 subsequently identified
the scalar witness described above. The allocation-metadata predicate assumed a
non-scalar shape, a short dtype list and an `aten` operator. Metadata validation
now accepts scalar shapes and verifies canonical dtypes and operator overloads
against the installed Torch registry. Neural FP16, sensitive FP32/FP64,
gradient, geometry, allocation-size and actual memory gates are unchanged.
Future rejection messages include phase, reason and the complete small witness.

Use the diagnostic below before another full pipeline. It queues one 15-minute,
same-node two-A100 job using the original frozen model and first synthetic
learnable batch. The original failed audit is wrapped to retain metadata; the
updated precision/shape/checkpoint observers then execute on a separate fresh
model, with the old offline verdict retained. No ROOT data or checkpoint
payloads are opened; no weights,
prediction payloads or production chain are saved/submitted. Each rank's
actual disposable optimizer-update count is reported.

The first diagnostic launcher attempt failed during file creation because the
submit host's default Python did not support `Path.write_text(newline=...)`.
That occurred before preflight or `sbatch`; no job was submitted. File creation
now uses an exclusive `Path.open` with explicit LF and fsync. Keep that partial
`diagnostics/relational_shape_22226692_v1` directory intact. Fresh `v2` output
was then collected as job 22226853. The next observer diagnostic
must use fresh `v3` output. Use the recorded Conda interpreter below.

```bash
/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python \
  scripts/submit_part_ev_relational_shape_diagnostic.py \
  --campaign checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_nativeauditfix1 \
  --output diagnostics/relational_shape_22226692_v3 --submit
# After the diagnostic job finishes:
cat diagnostics/relational_shape_22226692_v3/report.json
```

Omitting `--submit` prints a read-only proposal. An existing diagnostic output
is never overwritten, and an unknown submission acknowledgement is not retried.
`diagnostic_complete` / Slurm COMPLETED means collection finished. Both ranks'
`updated_precision_audit_passed` results concern this one audit only; they do
not admit production. The complete fresh benchmark and authenticated dispatch
remain mandatory, and the old failed campaign remains unchanged.

**Native allocation accounting correction (job 22226191):** the original
global size proxy wrongly classified the retained native `[B,128,N,N]` pair
map as forbidden replication in the relational head. The 128 channels already
contain eight 8-channel bias heads and the shared 64-channel EV stem. A local
full-length forward/backward reproduces this false rejection.

Audit-only observers now identify native forward operations by registered
module scopes and native backward operations by actual ancestors of the native
logits, captured before the relational head runs. Native allocations have their
own existing-layout bound and remain in `native_largest` and
`whole_model_largest`. `largest` retains the original strict bound for the new
head and every unproven operation, including all relational recomputation.
Whole-model maxima must reconcile with native/head/DDP-bucket records. These
observers return no replacement tensors or gradients and release their temporary
graph references and hooks after each audit. Deliberately oversized head
allocations still fail during forward, backward and recomputation; gradients,
buffers and RNG match an unobserved local run exactly.

The same duplicate-`attempt` timing collector bug as scalar/vector is also fixed
here. Architectures, numerical bounds, precision, training recipes and actual
90% memory admission remain unchanged. The old frozen failure is not reclassified
as a pass. A fresh source snapshot and complete A100 benchmark remain necessary;
the resulting `nativeauditfix1` retry is addressed by the metadata follow-up above.

This is a separate, fresh seed-101 execution of the relational graph-template
candidate alongside the full all-eight State-EV ParT backbone. Its equations,
dimensions, initialization and parameter registration are reused directly from
`part_ev_relational_template`: **2,358,233 parameters, 309 tensors**, including
30,771 parameters in 24 added tensors. The Tigris implementation is unchanged.

Training uses two same-node A100s on `tier3`, account `reu-aisocial`, with local
batch 256 and global batch 512. The GPU requests use eight CPUs and 128 GiB host
memory. The existing interpreter is
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`; nothing installs or
changes that environment. Each rank has one native training loader worker and
a disjoint file stream, independent native trimming and dropout. Rank zero
owns the continuous global-batch-512 selection validation stream, with two
workers; final finite-file evaluation uses one A100.

All retained native BatchNorm modules in **both** timing arms become
SyncBatchNorm, preserving parameter/buffer names, values and registration.
The relational head keeps its original LayerNorm. This declared distributed
adaptation changes normalization populations and stream/trimming execution.
SPORC results are not a matched-hardware causal comparison with Tigris. No
cross-platform checkpoint transfer or score-based platform selection is allowed.

## Queue from sporcsubmit

The observer diagnostic passed, but the subsequent full benchmark exposed the
stress-input defect described above. A complete new benchmark with the corrected
fixture is required; earlier partial timing records cannot authorize production.

Commit and push these files locally, then pull that commit into the SPORC
checkout. The launcher refuses dirty relevant source. Use a new output name;
do not reuse another campaign's output.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode plan --platform sporc \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_stressinputfix1

python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode pipeline --platform sporc --reviewed \
  --allocation-hours 120 \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_stressinputfix1
```

`plan` is read-only. Initial submission checks the actual existing environment,
frozen source, owned storage, partition/account and scheduler `--test-only`
feasibility. Live scheduler constraints can reject a request. These checks do
not constitute measured production admission.

The initial pipeline includes all four jobs:

```text
prepare -> benchmark -> summary/admission -> dependent dispatch
        -> one candidate training chain -> full-completion gate
        -> full-validation evaluation -> reporting
```

Summary runs after any benchmark termination so failed/missing evidence produces
a useful rejection. Dispatch runs only after successful summary, independently
reconstructs/authenticates admission, and automatically submits exactly one
candidate production chain. No second manual dispatch command is needed.
The reference arm receives disposable timing/correctness probes, not another
full control training. `--mode benchmark` deliberately omits automatic dispatch.

## Walltime and progress recovery

Without `--single-training-allocation`, the default per-allocation ceiling is
**120 hours (five days)**. A request may
be shorter. Measured worst-case training, validation, checkpoints, source audits,
increasing raw-stream replay and all four adversarial stresses determine the
actual requests. If necessary, admission chooses a serial continuation chain
with at most nine allocations (eight continuations), subject also to the
reviewed aggregate 480-hour training ceiling and live partition limit. It
rejects infeasibility instead of truncating the scientific budget or runtime
estimate. A five-day ceiling does not guarantee avoidance of maintenance.

For the explicitly requested single-allocation mode, use the full-run command
at the top of this document. That mode requires one complete measured request
within both the frozen/live per-allocation and aggregate limits; it disables
automatic segmented fallback. It does not disable progress checkpointing or
reviewed recovery.

Training saves at initialization, every 1,000 attempted updates, around each
validation transaction, and at a controlled stop. It retains two complete
restart generations and referenced selected weights. A 15-minute signal/deadline
margin supports checkpointed exit 75. Prequeued continuations accept only an
authenticated predecessor stop; arbitrary failures do not silently restart.
Both rank RNG states, native trimming/modes, loader generators, joint scaler
state, full Ranger moments/slow weights and all attempted/validation cursors are
restored. Raw loaders replay committed cursors without model updates, then
restore private RNG state exactly. A hard kill can lose the uncommitted tail.

After an unexpected interruption and once the old chain is terminal, reviewed
recovery uses the existing frozen execution:

```bash
python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode status \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_stressinputfix1

python3 scripts/submit_part_ev_relational_template_sporc.py \
  --mode resume --reviewed \
  --output checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_stressinputfix1
```

Resume authenticates the complete state, old scheduler records and original
admission. Unknown submission acknowledgements require reviewed reconciliation;
they never trigger blind duplicate submission. Numerical-health failures remain
blocking and require investigation.

## Verification and stage boundaries

Local software verification covers full-model CE/Ranger learning, original
numerical bounds, full-state restart, transactions, failed completion/evaluation
rejection, frozen dependency closure, controller idempotence and shell wrappers.
It does not supply A100/NCCL evidence. On the actual allocation, required gates
include full relational CUDA mathematics, native identity, independent active
FP32/AMP derivatives, all-eight native routes, actual SyncBatchNorm identity and
unequal-population arithmetic, DDP gradient agreement, joint overflow/fatal
failure handling, genuine ROOT replay, populated restart/I/O, phase memory
traces and measured runtime. No scalar/vector or particle-field numerical-policy
exception is inherited. All ten classes and nine destinations execute together.

Testing that incomplete/forged completion and prediction records are rejected
belongs to software verification. Actually completing **1,000,000 attempted
updates and all 50 committed validation checks** is required after training and
before evaluation. Completed reporting requires all fifty authenticated 100k
prediction chunks, the same selected checkpoint, and the full 5M validation
population. Durable per-chunk intents recover interrupted publication without
replaying a published file or producing a 51st chunk.

The locked data, four inputs, preprocessing, CE-only objective, Ranger, LR and
attempted schedule remain unchanged. The first maximum validation accuracy
selects one checkpoint. The full-validation result overlaps selection and is
not an independent-test result. Independent test data remain sealed. Existing
campaigns, environments, outputs and queues are not changed by this port.
