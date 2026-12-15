# SPORC forest port: decisions and verification

This independent namespace is authorized by the user's request for two A100s.
The complete original forest plan/contract and local implementation were reviewed;
no architecture, precision or tolerance change is introduced. The port shares the
actual Tigris forest modules and adds separately frozen distributed execution.
Tigris code, source snapshots, queued jobs and all other campaigns are preserved.

The explicit platform differences are SyncBatchNorm, disjoint per-rank file
streams/one worker each, local-256 native trimming populations, rank-specific
runtime RNG and coordinated DDP reduction/overflow. They preserve the nominal
global batch/exposure and optimizer, but do not establish cross-platform numerical
or score equivalence. Reports state SPORC two-A100/SyncBatchNorm and no matched
Tigris claim. No new matched control is trained automatically.

Full recommended production walltime in one allocation is the default. No old
five-day default or implicit short-segment fallback is inherited. The optional
bounded-chain mode requires an explicit initial reviewed choice; checkpoints and
terminal-job complete-state recovery remain available in either mode.

The reused SPORC infrastructure includes actual-autograd-node precision observation,
captured checkpoint ContextVars, closed FP32 DDP bucket allocations, exact shared
model/Ranger/counter snapshots plus private rank state, durable submission intents,
strict owned log patterns/accounting and transactional S4/S5 gates. The forest's
independent math/readout oracle and all strict health gates remain mandatory.
No other campaign's benchmark or diagnostic supplies evidence for this port.

The primary forest core remains one graph per jet with FP64 Cholesky/identity
solve and attached root/edge/assignment, entropy, count and distinct-root feature
summaries. DDP gradient buckets are allowed only for actual logged full FP32
inventory and closed operator names; they grant no exemption for head allocations.
The exact mixed-multiplicity health counts are reconstructed separately for each
contiguous rank slice. Full-valid stress must actually have 256x128 real nodes
on each rank. Low/high root/alpha overrides restore complete populated state.
Disposable activation is common-seed inside an RNG fork with exact replica checks
before and after; it never changes production initialization or rank RNG streams.

The forest trajectory policy retains exact immediate restoration, counters,
population/inventory/overflow and gradient finite flags. Only named independently
healthy later extrema can differ, with complete differences retained; Ranger and
model trajectories keep the original bounds. No broad rank-state waiver exists.

The actual target must provide accessible quota evidence, CUDA/NCCL, compatible
observer APIs, two A100s on one node, healthy full-capacity backward/recomputation,
real ROOT continuation, transient allocated/reserved GPU and host capacity, and
complete measured loading/validation/replay/I/O/report costs. These requirements
are implemented but no remote execution occurred here. Infeasibility blocks
submission/admission; no mathematics is reduced to fit.

## Verification, 2026-12-14

Used the existing `.tmp/regression-py310/Scripts/python.exe`, Python 3.10.22,
PyTorch 2.10 CPU and Weaver 0.4.17. No packages were installed. After focused
development runs, the complete then-current port suite was run from the repository:

```powershell
$sporcForestTests=(Get-ChildItem -Path tests/test_part_ev_latent_forest_sporc_*.py -File).FullName
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q @sporcForestTests --maxfail=3
```

**118 passed, 2 skipped, 12 warnings in 158.89 seconds.** This covers actual full
CPU model initialization and locked recipe comparison, all 308 gradient routes
and 23 head tensors through 16 Ranger successes and a separate fresh repeat,
four populated seven-update continuation trials, exact serialization/restore,
real CPU scaler overflow, generated ROOT private-loader/model continuation,
checkpoint/prediction transaction and completion rejection, populated worst-of-three
I/O, actual CPU precision/factor/solve/backward/recomputation, bucket-policy and
quota arithmetic, full-cost/single-allocation/explicit-continuation requests,
Slurm log/accounting/reconciliation, duplicate/unknown/partial-chain behavior,
frozen archive imports/construction/status/review outside the live checkout,
read-only CLI plan and real Bash wrapper syntax/torchrun routing.

The admission-controller fixture is explicitly synthetic remote metadata. It
executes the real mathematical oracle/gradient checks locally, then manufactures
the remote envelope only to test complete reducer acceptance and 23 resealed
tampering cases. These include changed raw mathematical operands, omitted joints,
recomputation, native/head gradients, normalization, rank population, quota,
capacity, restart, metrics/completion and CUDA-event timing. It cannot authorize
production. Generated ROOT uses synthetic files, cropped known three-constituent
padding for the CPU continuation fixture; actual unchanged maximum-capacity
ROOT/GPU continuation is mandatory in the remote benchmark. CPU SyncBatchNorm
single-process fallback is not a distributed normalization proof.

The two skips require actual two-A100/NCCL execution: normalization/gradients/
learning/overflow/restart and rank-consistent stress activation through 50 updates.
No A100 exists on this host. The original forest mathematical/model tests and
oracle remain shared unchanged; their previous Tigris S1 evidence is recorded
in the source package, and the new benchmark reruns all required actual-device
proofs rather than transferring its admission.

A subsequently added optional two-process CPU Gloo test could not initialize its
transport: `makeDeviceForHostname(): unsupported gloo device`, before any model
construction. `is_gloo_available()` returns true here; a direct loopback-device
probe reproduces the error. This is a missing local transport capability, not a
forest result. The [pinned upstream device factory](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/distributed/c10d/GlooDeviceFactory.cpp)
raises that error when no registered transport device can be created. The test
now probes actual device creation, skips only this exact unsupported-device
error, and propagates other failures. No fake backend, transport override or
production fallback was introduced.

```powershell
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q tests/test_part_ev_latent_forest_sporc_gloo.py -rs
```

**1 skipped in 4.77 seconds.** There is no claim of a successful local two-process
DDP execution. A compatible host can run this additional diagnostic; it explicitly
uses native BN/eval gradient comparisons because CPU DDP rejects SyncBatchNorm.
It does not replace the actual NCCL/SyncBatchNorm benchmark gate. Across the final
files the recorded results therefore comprise 118 passes and three explicit
hardware/backend skips, with no unresolved failing exercised test. Upstream
warnings concern deprecated JIT/AMP/mask APIs and CPU-only pinning.

One development launcher run had 38 passes and one failure: importing forest
health eagerly pulled Torch into the nominally stdlib-only plan/controller
path. The new port now resolves health validation lazily. The exact failing
test then passed, and the complete 118-test run includes it. This did not change
math, gradients, dtype checks or tolerances. Inherited twelve-update/five-day
fixture assumptions were changed explicitly to seven-update/full-allocation
forest policy; bounded-chain tests opt in rather than changing defaults.

The local read-only command succeeded and created no campaign:

```powershell
& .tmp/regression-py310/Scripts/python.exe -B scripts/submit_part_ev_latent_forest_sporc.py --mode plan --platform sporc --output checkpoints/part_ev_latent_forest_sporc/forest_2a100_s101_v1
```

It reports 2,383,690 parameters, two A100s, global 512/local 256, full single
allocation by default and approximately 9.087 GiB initial headroom including
reserve, while explicitly reporting an unverified remote environment and the
new uncommitted source. This is not a hardware, storage or live scheduler check.
Relevant files must be committed/pushed/pulled before immutable freezing.

Actual SPORC environment/observer/quota/account/QoS, NCCL SyncBatchNorm and rank
agreement, strict AMP oracle/gradient tolerances, complete actual ROOT/rank-state
continuation, maximum-shape transient capacity, and full measured walltime and
I/O remain pending S2/S3 gates. A failure blocks submission or automatic
production as appropriate. S4 actual training and S5 evaluation have not occurred.
No jobs were submitted or cancelled, environments modified, existing source or
campaigns edited, or independent test payloads opened. Software queue readiness
establishes neither production admission nor classification improvement.
