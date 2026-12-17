# Relational solver execution trial

Declared 2026-12-16 following approval to target solver/backward execution
efficiency. This is an implemented **opt-in diagnostic**, not a production
execution change or production admission. No existing package, frozen source,
campaign, environment or submission is modified by the trial. No job was
submitted while implementing it. The first allocated attempt stopped during
compiler bootstrap. The user subsequently supplied successful qualification
and paired timings for job 1433621, recorded below. Production admission remains
separate and blocked by the original cost rejection.

## Supplied completed trial: job 1433621

On 2026-12-17 the user pasted the bounded extraction from fresh `v3` output.
The report has `diagnostic_complete=true`, `phase=complete`, no error,
`authorizes_training=false` and wall time 876.86796 seconds. The host compiler
passed, as did all nine sweep cases and four full-model FP32/AMP cases, each
covering 309 parameter-gradient tensors. The five paired arm-report hashes
matched during the user's extraction. The remote raw files were not fetched or
independently audited in this session.

| Case | Eager seconds/attempt | Compiled seconds/attempt | Compute speedup |
| --- | ---: | ---: | ---: |
| Ordinary | 1.733993 | 1.487805 | 1.165x |
| Mixed multiplicity | 1.970872 | 1.522691 | 1.294x |
| Seam/tails | 1.875127 | 1.538896 | 1.218x |
| Extreme slack | 1.924059 | 1.530210 | 1.257x |
| Near symmetric | 1.938068 | 1.546988 | 1.253x |

All arms report zero post-warmup skips. Maximum paired CE absolute error is
6.5088272e-5. Allocated memory is unchanged at 34.8046 GiB; reservation falls
from 39.1504 to 38.6094 GiB. Diagnostic usage is 98,275,206 bytes, including
compiler cache and metadata at the reported check. This is successful supplied
engineering evidence within the diagnostic's bounds, not an accuracy/rejection
result, complete continuation proof or revised production admission.

Keeping the original loading allowance, other measured costs and 1.30 margin
fixed, substituting the slowest compiled synthetic time gives a conditional
24.2-day allocation estimate. About 1.22x additional compute throughput would
meet that conditional 20-day target. This does not replace an end-to-end
benchmark. The user approved the next [paired compiled one-/two-GH200 diagnostic](GH200_COMPILED_SCALING_DIAGNOSTIC.md);
earlier uncompiled scaling and compiler speedups are not multiplied as evidence.

## Observed GH200 attempt: job 1432347

The user supplied the allocated worker's stdout/stderr tail and saved report
summary on 2026-12-17. Slurm records `FAILED`, exit `1:0`, elapsed `00:02:30`.
The report has `diagnostic_complete=false`, `phase=qualification`,
`wall_seconds=145.33075188600924` and `cases=[]`. Archived-runtime import,
runtime-environment verification and compiler-import stage markers were printed.
This was an early error within the unchanged 30-minute limit, not a timeout.

The traceback stops inside Triton's CUDA driver initialization while compiling
`cuda_utils.c` into a Python-3.10/aarch64 support library. The invoked C compiler
was `/tools/bin/blindfold/gcc`, with `-shared -fPIC` and linkage to
`libcuda.so.1`. It returned exit status 1. The displayed extract contains the
failed command but not a specific compiler/linker diagnostic. Subsequent
user-supplied read-only shell checks establish that the selected path is RIT's
intentional blindfold placeholder: its message says the system compiler is
hidden and recommends an installed Spack GCC. This explains the invalid compiler
selection; it does not establish that a real compiler will pass the complete
CUDA build, numerical qualification or timing gates.

Triton's recorded build call redirects compiler stdout to `DEVNULL`; a wrapper
message sent there would not appear in the log. The user also supplied the
available compiler/module inventory and exact native compiler identities below.
Login-shell observations are supporting evidence; the new preflight and worker
must repeat qualification in their actual environments.

The failure occurred in sweep qualification before full-model qualification and
before paired timing cases. It supplies no validated optimization speedup,
production admission or final classification finding. The failed diagnostic and
original campaign remain evidence. The new diagnostic declares a different host
compiler selection as described below. No package/module installation, scientific
computation, tolerance or resource policy is changed, and this correction has
not submitted a new job.

## Pinned native compiler correction: fresh v3 diagnostic

The declared toolchain is the existing native ARM **Spack GCC 13.2.0** installation:

```text
/.autofs/tools/spack/opt/spack/linux-rhel9-neoverse_v2/gcc-11.4.1/gcc-13.2.0-fj4gaqbnf3r5wb3obg44xdiwztm6mxeg
```

The user verified both binaries report target `aarch64-unknown-linux-gnu` and
supplied these SHA-256 identities before a new timing attempt:

| Binary | SHA-256 |
| --- | --- |
| `bin/gcc` | `f0ce051e379ff9b37be51f4e6716494034a5f18e736399cf9e7de05eeb082748` |
| `bin/g++` | `aa1eff38c8fd56b969184f25f05834c7fe9e5df98d5df2c39f2ad90f68c51b01` |

`scripts/part_ev_relational_compiler_toolchain.py` selects these absolute paths
through job-local `CC` and `CXX` only. It does not unload blindfold, load modules,
install packages, change the existing PATH/library-path policy or modify the
recorded Python environment. There is no compiler-version search or fallback.
The updated declaration uses schema `relational_solver_execution_diagnostic_v2`;
this schema version is distinct from the fresh output directory's `v3` suffix.

Before any scheduler call, submission preflight checks both executable files,
resolved installation paths, binary hashes, version and target, then rechecks
hashes after the reporting commands. Each reporting command has a ten-second
timeout. Success is saved in `preflight_compiler.json`; failure retains phase,
reason and captured stdout/stderr in `preflight_compiler_failure.json`, before a
submission intent or job can be created. Existing runtime-equality, source,
storage and Slurm feasibility checks still follow. Preview remains read-only and
does not execute these remote checks.

The frozen worker exports the same absolute paths and repeats the identity,
version and target checks before CUDA setup. Failure preserves a non-admitting
`solver_efficiency.json` with `phase=host_compiler` and blocks all compiler-import,
numerical and timing stages. Passing this identity check does not prove that
headers, libraries, subprocess compilation or CUDA code generation work: actual
Inductor forward/backward compilation and every original qualification gate
remain mandatory. Both paired arms use the same declared host environment.

Keep the existing `v1` preflight failure and `v2` allocated failure unchanged;
use fresh `diagnostics/relational_solver_efficiency_1431309_v3` for this declared
correction. Its subsequently supplied completed result is recorded above.

## Evidence motivating the trial

The user supplied complete one-/two-node diagnostic summaries for jobs 1431666
and 1431667 plus bounded rank-report extractions. Across the five matched
512-by-128 cases, compute speedup is only 1.207--1.290x. Worst two-node time is
1.6188584 seconds/attempt, compared with the earlier **conditional** budget target
of 1.2728691 seconds. Another approximately 21.4% reduction would be needed under
that target's fixed-other-cost assumptions. Synthetic timings are not a new
full-schedule estimate. The archived 745.67-hour rejection remains in force.

All reports show gradient checks covering 309 active tensors, successful
two-rank unequal-population SyncBN and joint-overflow tests, and zero measured
or profiled skips. Initial warmup skips did occur. Memory reservation was about
39.14 GiB on one GPU and 19.67 GiB per distributed rank, below the original
90%-of-device limit. These are supplied diagnostic results, not classification
or independent-test results, and the remote files were not independently fetched
by this implementation session.

The ordinary-case native CUDA annotation range fell from about 323 to 170 ms,
while relational outer ranges went from about 754 to 800--831 ms. Each rank still
launched about 36,000 kernels per profiled attempt. Large host backward/launch
times and command-buffer stalls motivate targeting execution overhead. NCCL/rank
waiting is also visible. Annotated CUDA ranges and CPU operator-attributed device
times are different, overlapping views; their sums are not exclusive costs.
These findings do not isolate a unique bottleneck or promise a speedup.

## Fixed intervention

`scripts/part_ev_relational_solver_execution.py` factors the exact 32-sweep loop
into **four calls to the same eight-sweep function**. It uses TorchInductor via
`torch.compile`, with `fullgraph=True`, `dynamic=True` and CUDA graphs disabled.
There is no block-size search or backend selection on measured results. Fullgraph
capture rejects graph breaks. Compiler caches are isolated per execution and
per device/dtype/gradient signature; no global cache limit is increased. Dynamic
lengths remain within each family. Compiler errors, error suppression, new compilation
inside measured/profiled windows, and missing compilation evidence fail the trial.
There is no automatic eager fallback. Debug/eager backends exist only behind an
explicit CPU-test label and are unavailable through the job CLI.

The forward program retains every logsumexp, mask, gauge normalization and all
32 sweeps, with autograd through the complete finite sequence. All eight outer
updates, relation/objective computations, output diagnostics and existing outer
and readout checkpoint boundaries remain. No implicit derivative, detached state,
early convergence, reduced precision, objective change or dropped health check
is introduced. Compiler scheduling/recomputation *within* a block can differ;
its memory and numerical behavior require measurement. Higher-order compiled
derivatives are not qualified or advertised by this first-order training trial.

The adapter verifies both the archived 32-sweep loop and the eight-sweep block's
exact AST before replacing that loop
only, in memory. The rest of `_outer` uses the archive's original globals and
computation. It records the original function's source hash, rejects drift or
nested overlays, and restores the function on exit, including exceptions. The
overlay spans forward and backward; graphs must not escape it. Nothing is
written into the archived source or its output directories. Production does not
import or select this adapter.

Compilation can change floating-point results. Existing bounds are enforced;
they are not relaxed to admit a compiler. See the primary
[compiler API](https://docs.pytorch.org/docs/stable/generated/torch.compile.html),
[custom backend interface](https://docs.pytorch.org/docs/stable/torch.compiler_custom_backends.html)
and [numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).
These references motivate a mechanism, not an expected speedup on this workload.

## Required paired check

The new launcher authenticates the original `relational_template_s101_logpathfix1`
source, launch, preparation and completed benchmark using the existing metadata
authentication. It freezes four diagnostic scripts and three existing scaling
helpers in a **new diagnostic directory** with their own hashes. It imports the
model, fixtures, Ranger and all model dependencies from the original archive.
The actual installed runtime must equal that archive's environment. No installs,
ROOT/event reads, checkpoint payloads or independent-test data are involved.

One 30-minute, one-node GH200 allocation uses the same 12 CPUs and 128 GiB host
request as the scaling probe, with one visible GPU/task. It first checks:

- Original-loop versus compiled outputs and all four independent input
  derivatives at lengths 1,2,3,7,17,65,97,128 in FP32; FP64 additionally at length
  3, using the original mathematical/active-route bounds.
- Full active-model logits, CE and **all 309 parameter gradients** at lengths
  3 and 7, separately in actual FP32 and native AMP, versus archived eager
  execution. Initial/activated parameter identity and post-probe RNG must match.
- The unchanged 90% device-memory limit during qualification and each arm's
  warmup/measurement. Compiler caches count inside the original 512-MiB
  diagnostic allowance, with 4 GiB remaining free reserve. Exceeding either
  bound fails; no increased storage allowance is granted.

Each of the same five full-capacity cases then runs eager and compiled arms,
alternating which arm runs first by case. Each arm starts from fresh seed 101
with the same disposable active-route fixture, ten warmup attempts and three
ten-attempt synchronized windows. The last three warmups must settle; every
timed/profiled attempt must update successfully. Compilation is warmed before
timing, while its cold/qualification and warmup costs remain separately recorded.
The 30-minute allocation bounds the whole job, including compilation; a killed
or incomplete job supplies no successful comparison.

Paired global-input/initial/activated hashes must match. Attempt, skip, scale,
growth-tracker, LR and Lookahead clocks must match exactly. Complete paired CE
histories must satisfy the existing relative/absolute trajectory bounds, including
the 2e-4 absolute ceiling. This is intentionally more demanding than simply
recording throughput. Failures are retained, not tuned away. Native training
batch 512, Ranger/LR, all dimensions, precision and scientific exposure remain
fixed. Disposable attempts never enter production or initialize its weights.

Report the worst window for each arm, every case's ratio, unprofiled allocation/
reservation peaks and all raw scalar histories. Profile one extra attempt for
ordinary/mixed cases only, outside timing; retain all aggregate operators with
CPU/device total/self times and device types, without shapes, stacks or payloads.
Do not add overlapping scopes or infer a mature trajectory from these short
fresh-state probes. Completed arm reports survive a later pair failure and are hashed in the
comparison. A failing arm preserves its completed attempt history/windows in a
separate failure report. Qualification retains each completed/current case. The
final report records the failing phase, compiler evidence and error.

## Submission preflight correction

The user-supplied first `v1` attempt timed out after 180 seconds in a combined
login-node subprocess containing Torch, runtime metadata and full compiler
imports. It stopped before `sbatch --test-only`, before the submission intent,
and before any actual submission. The traceback cannot identify which import
or metadata operation stalled. No GPU comparison or scientific failure follows.
Keep that frozen directory unchanged. The subsequent `v2` allocated attempt is
recorded above; the next attempt uses fresh `v3` output below.

The corrected submission preflight retains the same recorded interpreter,
complete runtime-environment equality, CUDA package, storage/source and Slurm
checks. Compiler module availability is checked using `PathFinder` against the
installed Torch package paths, without executing compiler-package imports.
Missing modules still block submission. The 180-second subprocess limit is
unchanged. Flushed stage markers identify Torch import, runtime metadata import,
environment collection and compiler-module discovery. A timeout/error preserves
its captured output and last marker in `preflight_runtime_failure.json`, explicitly
before submission. A completed probe records its verdict/bindings in
`preflight_runtime.json`. This does not claim that compiler execution has passed.

Full `compile_fx` import and actual Inductor backend resolution are mandatory
inside the allocated GH200 worker, before all numerical qualification and timing.
Failure retains `phase=compiler_imports`, an error and non-admitting flags, and
blocks every later stage. Successful imports still do not replace actual
Inductor forward/backward parity or complete paired measurements. The worker
prints progress before runtime checks, compiler loading and numerical
qualification. No compiler check is removed, no fallback enabled, and no
numerical, training, resource or walltime policy is changed.

Correction verification: **67 passed, one unavailable-Gloo skip**, four upstream
warnings, in 26.84 seconds. New tests execute the generated metadata probe in an
isolated stdlib child with compiler packages that raise if imported; verify
missing modules and timeouts block submission; retain timeout stage/output; and
prove an allocated compiler-import failure prevents every numerical/timing
stage and leaves a failed report. Existing archive/source, queue transactions,
resource requests and scaling-helper regressions also pass. Syntax and
`git diff --check` pass. No remote action, environment change or submission was
performed while making this correction.

## Submission and interpretation

After transferring the updated scripts to Tigris, use its existing environment.
For the compiler correction, transfer these three files from local PowerShell;
the unchanged solver adapter and scaling helpers must already be present:

```powershell
scp .\scripts\part_ev_relational_compiler_toolchain.py .\scripts\submit_part_ev_relational_solver_efficiency.py .\scripts\diagnose_part_ev_relational_solver_efficiency.py ryreu@tigris.rc.rit.edu:/home/ryreu/atlas/Fresh_check/scripts/
```

Preview is read-only. `--submit` verifies the compiler and source/environment/storage
and actual account/partition/QoS feasibility with `sbatch --test-only` before its
single submission. Intent is committed first; missing/unknown acknowledgements
and existing output directories block blind retries. No dispatcher or production,
completion, evaluation or reporting jobs are created.

```bash
cd /home/ryreu/atlas/Fresh_check
PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
CAMPAIGN=checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1
DIAG=diagnostics/relational_solver_efficiency_1431309_v3

"$PY" -B scripts/submit_part_ev_relational_solver_efficiency.py \
  --campaign "$CAMPAIGN" --output "$DIAG"
"$PY" -B scripts/submit_part_ev_relational_solver_efficiency.py \
  --campaign "$CAMPAIGN" --output "$DIAG" --submit
```

The result is `$DIAG/solver_efficiency.json`, ten individual case/arm reports,
logs and bounded compiler caches. Every report is non-admitting. A failed compile,
parity check, warmup, paired trajectory, memory/storage bound or timeout remains
an engineering finding. It is not evidence against the scientific architecture.

Even a successful speedup would require a separately reviewed adoption into
fresh software and a new complete benchmark: actual streams/trimming, full
precision/health instrumentation, restart/continuation, validation/I/O, source
closure and measured full-schedule feasibility. Existing failed admissions stay
failed. No shortened exposure, weaker gate, larger resource ceiling or additional
full reference training follows automatically.

## Local verification

The initial overlay suite passed **13 tests**. An expanded focused run passed
**73 tests, one unavailable-Gloo skip**, in 53.80 seconds. It exercises actual
CPU AOT forward/backward through the sweeps and checkpointed/noncheckpointed
head, all input/head derivatives and eight outer histories; exact eager 4x8/32
parity through length 128; source/AST drift and exception restoration; frozen
dependency closure, read-only preview, preflight ordering, unknown submissions,
paired trajectory failures and unchanged storage bounds. CPU AOT is not CUDA
Inductor correctness or performance evidence.

The expanded model/math/checkpoint/observer run passed **113 tests** after fixing
compiler cache isolation. A subsequent broader run had 152 passes, one Gloo skip and one new
failure-test harness failure; the corrected controller
suite then passed **24 tests**. The final combined verification is recorded below.
A separate finite-program source-gate run passed **9 tests**.

Two intermediate engineering issues were corrected without changing numerical
bounds or global compiler settings: independent profiles shared a Dynamo code
cache, and the newly added failure-history test initially targeted the wrong
helper module and assumed a monotonic Lookahead counter. It now verifies the
actual modulo-six Lookahead counter alongside twelve RAdam updates. The original
optimizer was never changed. The source guard also rejects a seven-sweep block
regardless of convergence on any fixture.

A native CPU Inductor smoke attempt reached code generation but could not finish
because this Windows host lacks Microsoft's `cl` compiler. Nothing was installed;
this is a local toolchain limitation, not a successful native compiler test or a
failed CUDA/scientific result. Actual GH200 Inductor compilation, correctness,
full-capacity memory and measured speed remain pending.


Final combined regression: **154 passed, one unavailable-Gloo skip**, 22 upstream
warnings, in **104.46 seconds**. This includes both new suites, the existing
GH200 scaling helpers, independent mathematical references, deployed model,
checkpoint/exception handling, real autograd-thread observers and native shape/
precision audits. It verifies all 309 full-model CE parameter gradients under
CPU AOT execution and leaves actual CUDA Inductor qualification pending.
`git diff --check` and Python syntax checks pass. No production source file,
existing campaign, dependency environment or job was changed/submitted.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_relational_solver_execution.py tests/test_part_ev_relational_solver_efficiency.py tests/test_part_ev_relational_gh_scaling_diagnostic.py tests/test_part_ev_relational_template_math.py tests/test_part_ev_relational_template_model.py tests/test_part_ev_relational_autograd_observers.py tests/test_part_ev_relational_template_tigris_audit.py --tb=short --basetemp=.tmp/rel-solver-efficiency-verified
```

### Native compiler correction verification, 2026-12-17

The focused controller/toolchain run passed **41 tests**. The combined regression
including the new toolchain suite passed **171 tests, one unavailable-Gloo skip**,
22 upstream warnings, in **121.11 seconds**. New cases verify exact CC/CXX
selection, unchanged PATH/library variables, binary drift, wrong version/target,
nonzero compiler commands, timeouts with both captured streams, frozen source
and policy binding, failure before any scheduler call, and allocated failure
before CUDA or numerical/timing stages. Compiler reporting commands use labelled
CPU fixtures; these tests do not claim native GCC or CUDA compilation on Windows.
Existing solver, gradient, model, observer, transaction and resource tests still
pass, including generated worker shell syntax. Python syntax and
`git diff --check` pass. No remote check or job submission was performed.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_relational_compiler_toolchain.py tests/test_part_ev_relational_solver_execution.py tests/test_part_ev_relational_solver_efficiency.py tests/test_part_ev_relational_gh_scaling_diagnostic.py tests/test_part_ev_relational_template_math.py tests/test_part_ev_relational_template_model.py tests/test_part_ev_relational_autograd_observers.py tests/test_part_ev_relational_template_tigris_audit.py --tb=short --basetemp=.tmp/rel-toolchain-verified
```
