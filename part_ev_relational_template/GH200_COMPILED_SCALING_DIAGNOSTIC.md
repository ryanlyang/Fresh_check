# Compiled solver: paired one-/two-GH200 diagnostic

Declared 2026-12-17 following the user's approval to try matched one-/two-GH200
scaling with the qualified compiled solver. This is **diagnostic software only**.
It does not change production packages, installed environments, existing frozen
campaigns or earlier diagnostic directories. It cannot dispatch production.
No remote checks or jobs were run while implementing it.

## Question and existing evidence

The user supplied job **1433621** results from
`diagnostics/relational_solver_efficiency_1431309_v3`: complete qualification,
all five paired cases passing, 1.165--1.294x compiled/eager throughput and zero
post-warmup skips. Worst compiled time was **1.5469882 seconds/attempt**.
All 309 parameter-gradient comparisons passed at lengths 3 and 7 in FP32 and
AMP; sweep qualification covered FP32 lengths through 128 and FP64 length 3.
These are user-pasted metadata findings, not independently fetched raw evidence
or classification results.

Earlier **uncompiled** one-/two-GH200 scaling was 1.207--1.290x. It cannot simply
be multiplied by the separately observed compiler improvement. The next question
is the actual scaling of the **same compiled computation**. Substituting the
latest single-GPU synthetic time into the original cost breakdown, keeping
loading, validation/checkpoint costs and the 1.30 margin fixed, gives about
24.2 days. Approximately 1.22x additional compute throughput would meet that
conditional target. Neither number is a new production runtime estimate.

## Fixed work and resources

The initial submission creates exactly two diagnostic jobs:

```text
compiled one-GH200 baseline
  -> afterok: compiled two-node/two-GH200 measurement
```

Each allocation requests **30 minutes**, 12 CPUs and 128 GiB **per node**, one
task and one GH200 per node. The second job uses two nodes, with local rank zero
on each. No timeout extension, requeue, production tail or cancellation is
enabled. Both exact requests must pass live Slurm account/partition/inherited-QoS
preflight before either job is submitted. Actual NCCL is checked in the allocation.

Both jobs use global batch **512** and retained capacity **128**, with local
batches 512 and 256 respectively. They run the original five fixed cases:
ordinary, mixed multiplicity, seam/tails, extreme slack and near symmetric.
Global input hashes and fresh seed-101 initial/activated weights must match.
Activation is the previously declared disposable active-route fixture, never
production initialization. Every case resets the original model and complete
Ranger/scaler; it has ten warmup attempts, three ten-attempt measured windows,
and an extra profiled attempt for ordinary/mixed cases only.

The scientific model, all eight outer updates, all 32 attached sweeps, precision,
outer/readout checkpoint scopes, CE, Ranger and attempt-index learning rate are
unchanged. The exact solver overlay is the qualified **four compiled eight-sweep
blocks**, with no implicit derivative, detachment, early convergence or fallback.
Only those blocks are compiled; the full model and DDP wrapper remain outside
that compiler scope.

Single-GPU BatchNorm and two-node SyncBatchNorm retain the earlier scaling
diagnostic's declared distinction. Rank RNG seeds remain 101 + rank. Full
training trajectories across world sizes need not be bit-identical; this is a
labelled distributed execution comparison, not proof of an interchangeable
single-GPU scientific control. No production stream or independent-test data,
checkpoint/model payload or saved training state is read or written.

## Gates and evidence

The new launcher freezes ten diagnostic/helper scripts, request and generated
workers into a fresh directory. It authenticates the unchanged original archive
`checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1`,
including source, launch, preparation and completed benchmark identities. The
original failed production admission remains failed.

The existing pinned native Spack GCC 13.2.0 CC/CXX identities are checked before
any scheduler call, then on every allocated rank. No module is unloaded or
loaded, no package is installed, and the existing Python/PATH/library policy
stays fixed. Runtime metadata preflight discovers compiler modules without
executing them and checks archived environment equality, CUDA and compiled NCCL
availability. Errors/timeouts retain both streams and the last progress marker.
Actual compiler imports, code generation and cross-node collectives still have
to work in the allocation.

Every rank repeats the single-GPU trial's independent sweep and full-model
compiled/eager numerical qualifications with their original tolerances. An
additional full-model check compares the **eager global reference** with
**compiled local/DDP computation**, separately in FP32 and AMP at lengths 3 and
7, including all 309 parameter gradients. The eager reference runs outside the
overlay; compiled backward and checkpoint recomputation remain inside it.
The two-node job also retains unequal-population 3/5 SyncBN value, gradient and
running-statistic checks, plus the successful-step/rank-zero-overflow Ranger
coordination test. This does not replace full distributed continuation proof.

Compiler caches are isolated **per world and rank**, selected before Torch/
archived imports. Compilation is allowed in qualification and warmup, and its
cost is recorded. Missing compiled execution, compilation in measured/profiled
windows, unsettled final warmups, measured/profiled optimizer skips, nonfinite
loss/gradients or replica disagreement invalidate the result. Source/archive
identities are checked again after execution. No original check is bypassed.

Report every rank's raw scalar history, clocks, timing windows, unprofiled memory
peaks and aggregate full-size operator profiles without shapes/stacks/tensor
payloads. Report the **slowest window across ranks**, not an average. Inclusive
profile ranges overlap and must not be added as exclusive costs. The original
90% GPU memory bound, 32-MiB JSON limit, **shared 512-MiB allowance covering both
worlds' caches and reports**, and 4-GiB free reserve all remain enforced.

Summaries validate complete qualification, numerical bounds, cases, histories,
compiled evidence, memory, replica clocks and workload identities. Rank reports
are matched to gathered evidence and hashed. The second job reconstructs its
baseline from the saved raw one-rank report and authenticates the summary before
CUDA setup and again before publishing speedups. Failures retain rank, partial
qualification, failed-case histories or summary-failure metadata as applicable.
An incomplete/killed job or missing peer cannot produce a successful comparison.

## Queueing

Transfer the three new scripts from **local Windows PowerShell**, with the seven
unchanged helpers from the previous diagnostic already present on Tigris:

```powershell
Set-Location 'C:\Users\22rya\ComputerScience\CERN\Fresh_check'
scp .\scripts\submit_part_ev_relational_compiled_scaling.py .\scripts\diagnose_part_ev_relational_compiled_scaling.py .\scripts\part_ev_relational_compiled_scaling_policy.py ryreu@tigris.rc.rit.edu:/home/ryreu/atlas/Fresh_check/scripts/
```

Then in the **Tigris shell**:

```bash
cd /home/ryreu/atlas/Fresh_check
REL_PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
REL_CAMPAIGN=checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1
REL_DIAG=diagnostics/relational_compiled_scaling_1431309_v1

# Optional read-only preview; this does not create the output directory.
"$REL_PY" -B scripts/submit_part_ev_relational_compiled_scaling.py \
  --campaign "$REL_CAMPAIGN" --output "$REL_DIAG"

"$REL_PY" -B scripts/submit_part_ev_relational_compiled_scaling.py \
  --campaign "$REL_CAMPAIGN" --output "$REL_DIAG" --submit

squeue --me -o '%.18i %.38j %.12T %.12M %R'
```

Submission prints both job IDs and `queued_compiled_diagnostics_only`. Each
submission intent is saved before `sbatch`. An unknown acknowledgement, partial
two-job submission or existing output directory blocks blind retry; inspect
saved intentions, acknowledgements and accounting before recovery. The tool
does not automatically cancel, resubmit or queue another chain.

After both jobs finish, paste the two bounded summaries:

```bash
cat diagnostics/relational_compiled_scaling_1431309_v1/world_1_summary.json \
    diagnostics/relational_compiled_scaling_1431309_v1/world_2_summary.json
```

The directory also contains three `world_<world>_rank_<rank>.json` reports,
submission/preflight metadata, logs and bounded compiler caches. Every result
has `authorizes_training=false`. A promising measured speedup still requires
reviewed production adoption and a fresh end-to-end distributed benchmark for
real streams/trimming, validation, complete recovery and schedule feasibility.
There is no automatic production or new reference training.

## Supplied completed pair: jobs 1433664 and 1433665

The user supplied both summaries on 2026-12-17. Slurm records exit `0:0` for
the one-node job (8m45s) and two-node job (6m36s). Both summaries report
`diagnostic_complete=true`, `authorizes_training=false` and
`production_submission=false`. Total job durations include qualification and
compilation; the following measured windows supply the compute comparison.

| Case | One GH200 seconds/attempt | Two GH200 seconds/attempt | Compute speedup |
| --- | ---: | ---: | ---: |
| Ordinary | 1.462400 | 1.015364 | 1.440x |
| Mixed multiplicity | 1.519088 | 1.110213 | 1.368x |
| Seam/tails | 1.528302 | 1.109904 | 1.377x |
| Extreme slack | 1.561737 | 1.164297 | 1.341x |
| Near symmetric | 1.564321 | 1.156982 | 1.352x |

All five global-input and initial/activated-weight identities match across
worlds. The two-node report names distinct nodes gh-a-115 and gh-a-120;
GPU/runtime identities match the baseline on gh-a-031. The summaries share:

- Archive evidence: `a198d090576f16e4b837b90c7aac2863c091295d1e4b422cba81ece0c09ec99f`.
- Declaration: `0f59294f327cc2928fc0f68e22b148a6b43a68927a73f512d90bf1bf048e95f0`.
- Diagnostic source manifest: `dc93a65dc13ad556f6a2b04917016de20cf0e2a0c8aabd7634076c77bffc398f`.

The summaries reference hashes for all three raw rank reports. Those files,
their detailed qualification/memory/profile evidence and the remote frozen
bundle were not independently downloaded or reauthenticated in this review.
The findings here are the supplied summaries, not a fresh raw-file audit.

For a conditional cost calculation only, reuse the original 0.00696118-second
loading allowance, 15.4637014 hours of other base costs, 1.30 margin and 900-second
shutdown allowance. Substituting each world's slowest measured compute time
gives **24.49 days** for one GH200 and **18.47 days / 443.31 hours** for two.
The latter leaves **36.69 hours** under 480 hours. Its compute-plus-old-loading
bound is 1.1712584 seconds, below the earlier conditional 1.2728691-second target.
These calculations retain the original margin and all 1M attempts/50 checks;
they are not new measured end-to-end estimates. Two-node loading, validation,
checkpoint synchronization, compilation/startup and recovery costs can differ.
GPU-hour cost also increases when using two devices.

This result supports considering reviewed adoption of the compiled two-node
execution variant and a fresh full admission benchmark. Production remains
blocked until that variant has complete stream, normalization, restart,
continuation and measured full-schedule evidence. The original failed campaign
is not edited or retrospectively admitted. No classification improvement or new
full control training follows from this diagnostic. The `v1` directory is now
completed evidence and must not be reused for submission.

The user's subsequent implementation approval is realized in the isolated
[two-node production pipeline](../part_ev_relational_template_gh200/README.md).
It retains a fresh full admission benchmark and an exact 20-day request; this
diagnostic does not admit that pipeline or change the original failed campaign.

## Local verification

The first focused run passed **37 tests** in 25.34 seconds. It includes real CPU
AOT forward/backward through the deployed compiled/local versus eager/global
gradient check, all 309 parameters and overlay restoration. CPU runs do not
enable native CUDA AMP or establish two-node SyncBN/NCCL/Inductor behavior.
Additional metadata fixtures exercise both-resource preflight ordering, exact
dependency/intent handling, failed or ambiguous submissions, frozen dependency
closure, shell syntax, rank cache isolation, numerical/memory/clock failures,
baseline reconstruction and failed-case retention with real Ranger progress.
The combined verification passed **210 tests, one unavailable-Gloo skip**, with
24 upstream warnings, in **148.48 seconds**. It includes the new compiled-scaling
suite, pinned compiler gates, finite-program/AOT proofs, existing scaling and
single-GPU solver controllers, mathematical references, deployed model,
autograd observers and native shape/precision audits. The local CPU wheel lacks
a usable Gloo transport; this remains a skip, not successful distributed evidence.
Generated worker shell syntax, all four new Python files' syntax, and
`git diff --check` pass. Remote GCC execution, CUDA Inductor, per-rank cache
budgets, actual NCCL/SyncBN and measured compiled scaling remain pending.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_relational_compiled_scaling.py tests/test_part_ev_relational_compiler_toolchain.py tests/test_part_ev_relational_solver_execution.py tests/test_part_ev_relational_solver_efficiency.py tests/test_part_ev_relational_gh_scaling_diagnostic.py tests/test_part_ev_relational_template_math.py tests/test_part_ev_relational_template_model.py tests/test_part_ev_relational_autograd_observers.py tests/test_part_ev_relational_template_tigris_audit.py --tb=short --basetemp=.tmp/rel-compiled-scaling-verified
```
