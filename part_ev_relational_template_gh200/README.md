# Compiled relational pathway on two Tigris GH200 nodes

Independent execution variant implemented after the user's 2026-12-17 approval.
It preserves the relational architecture and locked JetClass recipe. Existing
single-GH200/SPORC packages, campaigns, diagnostics and jobs are unchanged.
`COPY_PROVENANCE.json` records the existing distributed implementation from
which checkpoint, transaction, admission and controller code was isolated.

The user's later explicit [direct-launch exception](DIRECT_TRAINING.md) supports
a fresh `--skip-benchmark` output with prepare -> dispatch -> 20-day training.
It leaves existing benchmark campaigns alone and labels its results unbenchmarked.
All benchmark admission descriptions below concern the default route.

## Scientific and execution boundaries

Fresh seed 101; full noncompact all-eight layerwise State-EV plus the unchanged
relational head; 2,358,233 parameters / 309 parameter tensors; eight outer updates
and 32 attached sweeps. Inputs, preprocessing, retained constituents, CE-only
objective, complete Ranger, LR milestones, global batch 512, 1,000,000 attempted
updates and 50 committed validation checks are unchanged. Benchmark weights
never initialize production. No independent test data or extra full control
training is authorized.

Training uses two distinct nodes, one GH200 and one rank per node, local batch
256, SyncBatchNorm, one native loader worker per rank and four CPU threads.
The two rank streams and trimming populations are explicitly declared; this is
not an interchangeable numerical single-GPU reference. Continuous training-time
validation remains root-only global batch 512, in FP32, with two loader workers.
Final routine evaluation uses the selected checkpoint on the full 5M validation
population, with the original metrics and class-wise rejection conventions.

Ordinary solver calls use the qualified Inductor four-by-eight-sweep execution.
Actual backend invocation counters detect silent compiler bypass; errors do
not enable an eager fallback. The original program/AST, precision, mathematical
constants, gradients and checkpoint boundaries remain fixed.
Every training attempt records and checks its actual compiled/audited/native
route before any optimizer update; aggregate counters cannot hide a later bypass.

**Explicit precision-audit execution:** PyTorch dispatch-based precision/shape
observers cause Dynamo to bypass compilation. Fully audited calls therefore
deliberately execute the original exact 32-sweep program, including audited
checkpoint recomputation. This retains every original observer and tolerance.
It is recorded separately from compiled calls; it is not presented as observed
compiled-kernel instrumentation. Health-only observations do not select this
audit route. The full benchmark qualifies compiled/eager values and all 309
gradients independently, retains the complete original eager precision audit,
profiles actual compiled full-capacity training separately, and measures the
actual mixture used by production. Native FP32 inference precision audits also
retain this explicit eager route.
The original independent mathematical/identity proofs retain their eager
interpreter. Separate compiled production-shaped fixtures cover every declared
solver length and all full-model parameter derivatives; higher-order compiled
derivatives are not claimed.

Pinned existing native Spack GCC 13.2.0 identities are verified through the same
CC/CXX policy as the diagnostics. No package installation, module load/unload or
change to the existing Python environment is performed. Inductor/Triton disk caches are
isolated by world/rank and bounded at a shared 512 MiB. They consume the existing
4-GiB disposable allowance; source/probe/storage/reserve ceilings are not raised.
After sealing the benchmark, 512 MiB remains reserved for future compiler writes.

## Pipeline and timing

```text
prepare -> benchmark -> summary/admission -> initially queued dependent dispatch
-> exactly one train -> complete -> evaluate -> report
```

Summary runs after any benchmark exit so failures remain visible. Dispatch
depends on successful summary, authenticates its own queued identity and
independently reconstructs the raw evidence. It never trusts a green summary
alone. Unknown acknowledgements and partial chains retain durable intentions
and block blind retries or a second production root.

Benchmark and training request two nodes, each with one GH200, 12 CPUs and
128 GiB host memory. Each node independently retains the original 90% host/GPU
memory bound; one node's spare memory cannot hide another node exceeding its
allocation. Benchmark requests **150 minutes / 02:30:00**, with an 8,100-second
(2-hour-15-minute) internal bound and the existing 15-minute shutdown margin.
The shorter allocation does not shorten any required benchmark work; incomplete
evidence still blocks production. Production requests **exactly 28,800 minutes /
20-00:00:00**, not the shorter measured recommendation. The measured required
minutes and aggregate cost remain independently recorded and must fit 480 hours
with the original 1.30 margin and shutdown allowance. A smaller live limit is
rejected; requests are never clamped or split to force admission. The initial
preflight tests the full 20-day resource request without submitting production.
The real production request is preflighted again after admission.
Before source freezing, every test-only request uses the existing checkout
launcher, including the extra 20-day resource probe. After freezing, preflight
uses the snapshot launcher. Rejected requests expose Slurm's diagnostic output
and stop submission; the resource probe never submits or admits production.

Cold compilation/startup and candidate warmups are conservatively included in
the estimator. Compilation in measured training windows is forbidden. Real
train/validation loading, native trimming, full-capacity adversarial fixtures,
all validation checks, checkpoint/selected-weight I/O, replay, finite-file
evaluation and metric/report costs remain mandatory measured components. The
earlier synthetic 18.47-day calculation is motivation, not production admission.

Production stops after the full scientific budget even if it finishes earlier
than 20 days. A 15-minute shutdown margin protects controlled checkpoint commits.
Complete model/buffers, Ranger moments and slow weights/counter, scaler, rank RNG,
trimmer modes/state, private loader generators/cursors, validation transactions
and selected checkpoint are retained. Compiler objects are not scientific state.
Each private rank record covers its one visible CUDA generator; both rank
records are mandatory. Same-node/two-visible-GPU checkpoints cannot be adopted.
Startup compiler proofs use disposable fixtures before fresh initialization or
state restoration; they never advance production counters or streams.

Interrupted progress is recoverable through the existing reviewed resume path,
with source/authority checks, latest/previous generation authentication, exact
restore and replay without optimizer updates. Old chain jobs must be terminal;
there is no automatic extra training allocation, migration or duplicate chain.
Replay and observed lost tails remain separately reported. Full distributed
recovery must pass the benchmark before production can be admitted.

**Approved native-skip restart revision (schema v2):** each of four disposable
continuation trials must complete 12 successful updates within 64 attempts,
matching the uninterrupted attempt/skip history and preserving all original state
and CE bounds. Parameters and complete Ranger state must stay exact on a skip;
native BatchNorm buffers and RNG continue through the forward and must match
across restored trajectories. Health is captured on every attempt without
turning ordinary compiled calls into eager audits. Summary and dispatch reopen
the bounded raw state/health packets and independently reconstruct the proof.
See the [approved review](RESTART_SKIP_ADMISSION_REVIEW.md). The original failed
schema-v1 campaign remains failed and unchanged; use a fresh output for v2.

## Stage-specific gates

| Milestone | Required evidence | Blocks |
| --- | --- | --- |
| Benchmark queue-ready software | Applicable local math/gradient/learning/continuation, transaction, source-closure and submission tests; remote gates encoded and explicitly pending | Queue-ready claim |
| Remote preflight | Actual ARM interpreter/compiler/runtime, committed clean frozen closure, storage, account/partition/QoS and exact initial/full-20-day request feasibility | Initial submission |
| Production admission | Actual queued preparation and complete two-node benchmark; original numerical/health/memory/restart/continuation gates plus compiled/eager, actual compiled execution and measured full-schedule proofs | Automatic production dispatch |
| Training completion | Authenticated 1M attempted updates, all 50 committed checks, continuation bookkeeping and selected checkpoint | Evaluation |
| Evaluation completion | All 50 finite validation files / 5M events; matching checkpoint and prediction chunks; complete metrics | Completed reporting |

Pre-production software tests exercise rejection of incomplete/forged completion
and evaluation evidence. Actually completing training/evaluation belongs to
the later stages, not initial benchmark admission. The default route waives no
check; the separately authorized direct route explicitly bypasses benchmark
admission and measured feasibility as documented above.

## Queueing after local verification

Commit/push the new variant, scripts, wrappers and required documentation; then
pull on Tigris. Source closure deliberately refuses relevant uncommitted code.
Use a fresh output; preserve the original rejected campaign and all diagnostic
directories. In the Tigris shell:

```bash
cd /home/ryreu/atlas/Fresh_check
REL_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
REL_OUT=checkpoints/part_ev_relational_template_gh200/compiled_2gh200_s101_20d_restartv2

"$REL_PY" -B scripts/submit_part_ev_relational_template_gh200.py \
  --mode plan --output "$REL_OUT"

"$REL_PY" -B scripts/submit_part_ev_relational_template_gh200.py \
  --mode pipeline --output "$REL_OUT" --reviewed
```

The second command queues prepare, full benchmark, summary and dependent
dispatch. Passing admission automatically creates one fresh production chain.
The `--reviewed` flag records the user's authorization; it does not bypass any
software, runtime, source, storage, correctness or feasibility gate.

## Verification status

Before the native-skip revision, the broad local regression passed **377
tests, with 3 skipped**, in 458.67 seconds on Windows/Python 3.10, Torch 2.10
CPU and Weaver 0.4.17. It covers this variant, the compiled solver/toolchain and
scaling diagnostics, native mathematics/model/audits, and the existing distributed
controller suite. The skips require unavailable usable Gloo transport (one test)
or two actual A100s/NCCL (two inherited tests).
The subsequent 150-minute benchmark request and matching internal cutoff passed
all 10 focused resource, initial-pipeline and submission-preflight checks.
The pre-freeze launcher correction subsequently passed 20 source/preflight,
resource, dispatch and submission-rejection checks, including reproduction of
the missing-launcher failure and verification that rejected preflights stop.

**Schema-v2 benchmark queue-ready software:** the affected four-module suite
passed **89 tests** in 678.99 seconds. Three subsequent focused tests passed in
149.90 seconds with stricter generator and native-buffer validation; the final
cross-process witness-order check also passed. The suite includes CPU FP16 and
FP32 forward execution, native GradScaler overflow injection after the disk
boundary, four matching 13-attempt/12-success paths, full independent numerical
packet reconstruction, unchanged BatchNorm forward behavior, all-skips exhaustion
at 64 attempts, stopped-probe failure evidence, and resealed bad proof rejection.
These are local CPU/software results, not actual two-node production admission.

Evidence includes real CPU AOT forward/backward for all 309 parameter tensors,
complete populated Ranger/checkpoint continuation, precision-observer routing,
fatal silent-bypass checks, frozen-source imports, shell syntax, exact resource
requests, one-chain dispatch and negative completion/evaluation/admission gates.
Synthetic controller witnesses test rejection/reconstruction; they cannot admit
production or establish CUDA correctness or speed.

Actual remote preflight and two-node full preparation/benchmark, compiled-plus-
audit behavior under CUDA, restart/continuation, memory, storage and measured
20-day feasibility remain pending. No new remote job or environment change has
been performed by this implementation session.
