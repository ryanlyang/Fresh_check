# Four independent two-A100 SPORC ports

These are new, isolated executions of the current particle-measurement axial,
competitive sparse-code, mixed orthogonal and reciprocal refinement candidates.
Their mathematical implementations are imported unchanged from their original
packages. Existing Tigris/SPORC campaigns, snapshots and configurations are not
modified. No jobs were submitted during this work.

| Port and individual commands | Candidate parameters | Benchmark request |
| --- | ---: | ---: |
| [Measurement axial](../part_ev_measurement_axial_sporc/README.md) | 2,539,618 | 06:00:00 |
| [Competitive sparse code](../part_ev_sparse_code_sporc/README.md) | 2,327,478 | 03:00:00 |
| [Mixed orthogonal](../part_ev_mixed_orthogonal_sporc/README.md) | 2,298,006 | 04:00:00 |
| [Reciprocal refinement](../part_ev_reciprocal_refinement_sporc/README.md) | 1,238,324 | 02:15:00 |

The allocations use SPORC `tier3`, two same-node A100s, eight CPUs and 128 GiB
host memory. One process owns each GPU. The existing interpreter is
`/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python`; nothing installs or
changes that environment. Account/QoS, GPU type/capacity, actual environment,
source, storage and live scheduler limits are checked on SPORC. The benchmark
requests preserve the earlier choices except for axial and mixed: actual job 22237138
exhausted its evidence budget, so its next independent benchmark requests six
hours. Mixed job 22239902 exhausted its work deadline during control timing;
the user approved a four-hour SPORC retry on 2026-12-21. Native/Tigris defaults
remain unchanged. Sparse still uses three hours even though its original config says 135
minutes. No original config was changed. Fifteen minutes are reserved for orderly
shutdown; an unfinished benchmark fails admission instead of shortening its work.

The scientific recipe remains fresh seed 101, CE only, unchanged Ranger/RAdam/
Lookahead and LR, global batch 512, one million **attempted** updates, and fifty
committed validation checks. There is no extra full reference or mechanism-control
training. Both native class-attention blocks and each candidate's current
architecture, initialization, precision rules and numerical tolerances remain.
Independent test data stays sealed. Final evaluation here is the locked complete
5M validation population; reports explicitly distinguish it from an independent
test result and from the 1.28M-per-check selection curve.

Distributed execution is explicitly versioned as `same_node_two_A100_DDP_v1`.
Each rank receives native disjoint file shards and local batch 256, with one
native persistent worker per rank. Rank 0 owns the continuous validation stream
at batch 512 with two workers. After loader construction, model-process RNG is
seeded as `101 + rank`. Native rank-local trimming is retained. CUDA uses native
SyncBatchNorm for the **same population** each original BatchNorm consumed:
valid triangular pairs in axial, native padded populations elsewhere. The
conversion retains parameter objects, names, order, affine values, running
buffers, epsilon and momentum. A BatchNorm1d-compatible SyncBatchNorm subclass
lets the original complete-state and counter validators remain applicable.
Model construction explicitly fixes the same two Torch CPU threads in preparation,
review and workers: native FP32 orthogonal initialization can otherwise differ
bitwise with CPU execution width. Its formula and private seed are unchanged.

CPU/Gloo tests use a separately labelled, differentiable global-statistics
equation adapter because native CUDA SyncBatchNorm does not execute on CPU DDP.
Those tests do not certify CUDA execution. Unequal rank populations are checked
against concatenated native BN, with nondegenerate weighted objectives; admission
independently reconstructs the values, input/affine gradients and unbiased running
variance from explicit FP64 equations.

These choices change normalization/trimming populations, stream partitioning and
floating-point execution relative to one GH200. Checkpoints are not migrated
between platforms and scores are not selected across platforms. A completed,
compatible two-A100 full-LW reference still requires an explicit compatibility
audit for an architectural claim. No fresh full control is silently authorized;
the built-in native control is a disposable timing/capacity probe only.

| Milestone | Evidence and blocked action |
| --- | --- |
| Benchmark queue-ready software | Local mathematical, gradient, learning, restart, source-closure, transaction and fake-scheduler checks. Remote requirements are encoded and pending. Relevant executable changes must be committed and synchronized before freezing. |
| Initial remote submission preflight | Existing environment/interpreter, source/config, storage, account/partition/QoS and initial requests. A failure blocks initial submission. This does not claim measured production feasibility. |
| Production admission | Actual preparation and two-A100 benchmark, independently reconstructed raw proofs and authenticated completed owned allocations. Summary and the initially queued dispatcher each repeat this audit. Missing/failed/partial evidence blocks production. |
| Training completion / evaluation eligibility | Complete model/Ranger/private states, exactly 1M attempted updates, all 50 transactional checks, continuation bookkeeping, first maximum-accuracy selection and checkpoint identity. Incomplete training blocks evaluation. |
| Evaluation completion / reporting | All fifty official validation files, 5M balanced events, matching checkpoint/source/data contracts, prediction bytes and per-file labels. Incomplete or changed chunks block completed reporting. |

`--mode pipeline --reviewed` queues this complete initial dependency chain:

```text
prepare -> benchmark -> summary/admission -> dependent dispatch
        -> exactly one candidate train -> full-completion gate
        -> evaluate -> report
```

Summary runs after benchmark termination, including failure; dispatch requires
successful summary. Dispatch is already queued initially and needs no second
manual command after admission. It ignores a saved green summary as authority,
rebuilds the raw evidence, authenticates allocations, checks live production
requests and submits only one candidate chain. Durable unknown submission
intents are never blindly retried. Partial chains require reviewed reconciliation;
they never trigger another automatic train. There is no benchmark-skip mode.

`--mode benchmark --reviewed` is an explicit **benchmark-only** alternative:
prepare, benchmark and summary, with no dispatch or automatic training. Select it
when only benchmarks are desired. Individual READMEs provide both commands.

The benchmark repeats the native independent FP64 finite-program/derivative
references, all fixed FP32/FP16 gradient and forward qualification cases,
checkpoint-recomputation and input/structural checks on both A100 ranks. Old
source labels that said "GH200" are relabelled accurately; only that literal
hardware-label check is replaced by the stronger SPORC device/job/rank binding.
Required numerical comparisons and limits are unchanged. The SPORC mixed
qualification now uses fixed backward scale256 with authenticated raw unscaling;
production precision is unchanged. See the [2026-12-21 findings](DIAGNOSTIC_FINDINGS_20261221.md).
Historical numerical failures
are not waived or treated as evidence that a scientific mechanism cannot work.

New distributed proofs check serial-versus-DDP values and every parameter gradient
at N=3/7/128, weighted global normalization, local errors, joint overflow and stop
propagation, recovery after overflow, fresh learning and repeated initialization.
Seven full-state trajectories cover uninterrupted/repeat/disk/rolling recovery
and three injected-overflow recovery trials, with twelve successful tail updates
and a validation boundary. Actual ROOT train/validation replay is also mandatory.
Exact immediate restoration is checked separately from the original bounded
floating-point trajectory and CE comparisons. All discrete counters, private RNG,
scalers, stream fingerprints and modes remain exact.

Both disposable timing arms run 20 warmups and 4,200 real-loader attempted updates
in the original five windows. They also measure full local 256 x 128 capacity,
backward/recomputation, validation, FP32 inference and settled allocation growth.
Candidate probes include near-collinear and mixed-multiplicity cases, complete
restart and selected-weight I/O (worst of three), actual finite-file prediction
I/O, raw replay rates, a fresh-process 5M synthetic metric reduction, and actual
operation profiles. Maximum-capacity fixtures are prepared once, so fixture
generation is not incorrectly charged to every production update. Both-rank
allocator peaks, whole-process-tree/cgroup high water, transient phases and
clean worker retirement must pass the existing 90% memory and numerical gates.
Parameter counts or sparse/low-rank asymptotics never establish feasibility.

Production requests the **entire measured run** with the original 1.30 safety
factor and measured shutdown reserve. Validation, checkpoint writes, loading,
startup, audit and evaluation work are included. There is no arbitrary five-day
cap and no automatic allocation splitting. A real live Slurm limit violation is
reported as infeasible; the request is not clamped and the experiment is not
reduced. Explicit later recovery budgets remaining work plus actual-cursor raw
replay; at most eight reviewed recovery submissions are allowed.

Checkpoints retain shared parameters/buffers, complete Ranger/RAdam cache and
moments, Lookahead slow weights/counter, and both ranks' scaler, Python/NumPy/
CPU/all-visible-CUDA RNG, trimmer/mode, private loader generators and consumed/
last/next-batch witnesses. Full shard/worker/seed descriptors are frozen and
checked on resume. Replay performs no model or optimizer updates, then restores
model-process RNG. Validation, selection and continuation commit through an
atomic pointer with two retained restart generations. Incomplete validation is
rolled back to its prior committed cursor.

Outputs live only under each port's own `checkpoints/<port>/<new-run>` directory.
Snapshots include the selected original implementation, shared execution code,
all transitive local dependencies, scripts, exact approved YAML bytes, original
plan/contract/handoff and these READMEs. No other candidate port is required.
Relevant dirty source blocks freezing; there is no implicit commit or campaign
patching. Raw proof retention is bounded at 16 GiB per port, including a 2-GiB
serial-proof allowance and at most 96 bounded restart packets (128 MiB each).
Native smaller numerical packet bounds remain. Production separately reserves
two retained plus one transactional restart generation, bounded selected weights,
5M predictions, logs/reports and a 4-GiB free-space reserve. Nothing deletes
foreign output to manufacture headroom.

Local verification uses existing environments only. The full two-rank CPU tests
ran on Python 3.14.3 / PyTorch 2.12.1+cpu with Weaver 0.4.17; the earlier
Python 3.10 / PyTorch 2.10.0+cpu environment passed serial tests but its Windows
Gloo transport could not initialize. Working local Gloo is distinct from the
recorded remote CUDA/NCCL environment. The suite is
`tests/test_part_ev_transformer_sporc.py`; its mathematical, two-rank learning,
seven-trajectory restart, real worker-retirement, production-engine replay,
transaction, fake-scheduler and frozen-closure checks use synthetic inputs only.
The learning probe checks >=1% CE improvement with identical final BN buffers and
all active parameter paths. Changed-parameter names are descriptive: bitwise
movement of every pre-BN bias is not required. No architecture or tolerance was
changed to resolve that overstrict software check.

**Remote-only and still pending:** actual two-A100/NCCL SyncBatchNorm/AMP numerical
banks, full-capacity device/host memory, real ROOT loader/restart/retirement,
filesystem/runtime measurements, actual environment and Slurm admission. No
production admission, runtime improvement or classification gain has been
demonstrated by the local tests. A remote failure must stop this candidate's
automatic production without affecting any existing campaign.

The [first remote failure investigation](FAILURE_DIAGNOSIS_20261220.md) separates
axial's benchmark deadline, sparse's `NODE_FAIL`, and mixed/reciprocal AMP bound
failures. It documents the prospective correction, diagnostic and remaining GPU
work. No partial benchmark or diagnostic report authorizes production. New
benchmarks publish `benchmark_progress.json` and stage/arm/phase-labelled logs;
the progress file is diagnostic only and cannot replace `benchmark.json`.
The [subsequent GPU diagnostic findings](DIAGNOSTIC_FINDINGS_20261221.md)
document the mixed qualification correction, exact binding of the shared
FP32/AMP evidence pool, and reciprocal's still-blocking forward-force errors.
The [later three-retry audit findings](AUDIT_FAILURES_20261221.md) distinguish
sparse's saved-A100-versus-CPU physical geometry mismatch, axial's mapping-type
boundary and mixed's insufficient 2.5-hour benchmark budget. The shared
benchmark now reconstructs its complete independent rank proofs before long
timing and repeats that reconstruction at final admission. Error labels retain
the method/rank/check context. The original numerical gates and production
requirements remain. The approved mixed resource change applies only to fresh
SPORC requests; a geometry-policy revision for sparse and mixed remains unapproved and
unimplemented. Failed campaigns are never patched or reclassified.

Initial local verification completed on 2026-12-20: **47 distinct checks passed** across
two final invocations, with no remaining local failures:

```text
pytest -q tests/test_part_ev_transformer_sporc.py -k 'not learning_and_rolling'
46 passed, 1 deselected (306.99 s)

pytest -q tests/test_part_ev_transformer_sporc.py -k learning_and_rolling
1 passed, 46 deselected (827.99 s)
```

The longer test retains the actual live learned model/Ranger/scaler for its
uninterrupted baseline, then also restores into freshly constructed model,
DDP, optimizer and scaler instances. All four candidates passed all seven
trajectories. These CPU test durations are not production-runtime estimates.
All eight shell wrappers passed `bash -n` and LF checks; all four plan commands
ran read-only and returned the documented benchmark durations. Python source
compilation passed. JUnit records are local scratch artifacts under `.tmp/`.

Resolved engineering findings included equivalent Windows extended-path spellings
during concurrent proof publication, canonical dictionary representation during
raw-state checking, CPU thread width during native orthogonal initialization,
the overstrict all-parameters-must-move check, and the distinction between file
inventory order and locked YAML label order. Link/containment guards, exact tensor
restoration, all-route gradients and numerical tolerances remain. Sparse-code
full-batch usage/density, dictionary-coherence and feedback diagnostics are
retained as descriptive statistics and rank-specific production logs; they do
not alter the objective or corrective training. Startup projections include
measured first-fetch and forward/backward/optimizer settling work.
