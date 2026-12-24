# Axial checkpoint and safety-check execution diagnostic

Approved development scope: 2026-12-23. This is a separate, disposable two-A100
diagnostic. It does not submit production, open independent test data, change
environments or modify the original axial candidate/campaign. The source
baseline is the complete frozen benchmark in `axial_s101_mass_v1`, job 22252922;
its supplied summary reported the 20-day single-allocation feasibility failure.
The old summary and source remain untouched; this diagnostic does not replace
their production admission procedure.

The supplied timing breakdown reconstructs 52,069 minutes: 34.602 budgeted days
of full-capacity training, 1.069 days of validation, 0.464 days of restart writes
and smaller startup/write/reserve terms. Ordinary streaming training averaged
1.064 seconds/attempt; the conservative capacity-plus-loading rate was 2.300.
Streaming live allocation peaked at 4.63 GiB, full-capacity training at about
7.55 GiB, and the whole candidate arm at 8.36 GiB. Reserved peaks were higher
(23.625 GiB on rank 0); allocated and reserved peaks remain distinct constraints.
These are user-supplied measurements, not new measurements of this diagnostic.

## Exact changes under test

The original architecture, 2,539,618 parameters, all 595 parameter objects/names/
order, initializer, eight width-64 four-family stages, both attention axes,
physical/ordinary-EV/State-EV paths, FFNs and both native class blocks are reused.
The stage adapter re-registers the original stage's children without drawing
random numbers, copying weights or changing equations. Query tiles stay 32.
There is no normalized-pair cache, compilation, vectorization or changed dtype.

The six executions cross three checkpoint arrangements with two finite-state
predicates. The unchanged nested baseline is retained; stage-only removes the
inner tile checkpoints, and tile-only removes the outer stage checkpoints.
The batched predicate computes the same finite checks, combines flags by device
and reads one scalar per device. Original cadence, rank coordination, input/
label/BN/overflow/optimizer checks and failure boundaries remain. Only the
captured runtime finite-state predicate is replaced in a separate context;
original modules/globals and other architectures are not patched.

This is an explicitly versioned **diagnostic exception** to the original plan's
fixed nested-checkpoint program. No alternative is selected for production here.
The prohibited full normalized-stem cache remains prohibited. Any production
adoption needs a separately frozen execution descriptor and a fresh complete
admission benchmark with unchanged numerical limits, memory gates and runtime
accounting. The old 36.16-day estimate is not reduced to create admission.

Fresh seed 101 and native Ranger/RAdam/Lookahead/GradScaler/LR are used. All probe
states are disposable; no diagnostic weights enter production. Training steps
use CE only. No full control training is created. Future production still owes
the original global 512, million attempted updates and 50 committed checks.

## Proof and measurement scope

- Independent FP64 equations/gradients at N=65, all eight states and 595 tensors.
- FP32 and actual CUDA FP16 training-mode checkpoint parity at fixed N/seeds
  (3,618), (7,1770), (65,4291), (128,4291). Raw logits/CE, every parameter and
  QKV/head gradient unit, input gradients, BN buffers and forward/backward RNG
  are retained. The original bounds are reconstructed on CPU.
- Finite/NaN/Inf/nested/empty-state truth tables, with actual scalar-read counts.
- Each execution runs 16 successful synthetic-fixture Ranger updates, then a
  12-success continuation split after three successes, allowing at most 64
  attempts per short phase. A scaled gradient becomes nonfinite on rank 0
  before native unscale, verifying a coordinated skip with exact unchanged
  optimizer state. Native complete payloads are serialized and restored twice.
  Immediate restoration is exact; later model/Ranger/loss trajectories use the
  existing bounded criteria. Both ranks' private RNG/scaler/mode/generator and
  consumed/next-stream witnesses remain exact. The stream is synthetic: this
  does not replace the original actual ROOT-loader/validation transaction gates.
- Unprofiled global-512/local-256 measurements at N=128 and N=64: ten settling
  plus forty timed complete forward/backward/Ranger attempts, windows [20,20].
  All six arms run in forward then reverse order. Both ranks and complete
  transient allocated/reserved peaks are retained. N=64 is a synthetic
  representative post-trim shape, not a new production constituent cut.
- Separate full-size CUDA/CPU timelines for the original baseline and all three
  batched executions. Each profiled step is compared with an independently
  replayed unprofiled witness (all gradients/loss under the original bounds,
  exact RNG/fixed buffers/discrete clocks and bounded floating BN trajectories).
  Within each parity execution, all BN buffers must remain exactly unchanged
  from forward through checkpoint backward; counters are always exact.
  Raw copying and profiling never enter the ordinary timed windows. Self and
  inclusive times are reported separately; nested scopes are not added into
  percentages. Actual input shapes are stored explicitly; profiler shape
  recording is disabled to avoid retaining additional tensor references at full
  capacity. Unsupported device-time fields are marked, not replaced by invented
  zero measurements. These fixtures do not time authentic ROOT loading or full
  validation/checkpoint I/O; the new full benchmark must measure those again.

The job requests **120 minutes, two same-node A100s, eight CPUs, 128 GiB** in
`tier3`, using the original existing interpreter/account/QoS. A 900-second reserve
is retained. The raw-output ceiling is 4 GiB, source ceiling 256 MiB, and free
reserve 4 GiB. No files are deleted to make room. TERM/deadline interruption
fails the diagnostic rather than shortening its declared measurements.

The snapshot copies the complete original frozen source and metadata, then adds
only the committed allowlisted diagnostic files. The old source is never
overwritten. Every submission has a durable intent; an unknown acknowledgement
blocks retries until explicitly reconciled against the exact owned Slurm job.
Workers authenticate allocation, environment, GPU/driver, source and interpreter.
Pending acknowledgement reconciliation uses requested TRES; worker/review
authentication requires actual allocated TRES, following the
[Slurm accounting definitions](https://slurm.schedmd.com/sacct.html).
The interpreter may be a normal symlink; artifact/source symlinks are forbidden.

Completed Slurm execution is not qualification. `review` authenticates the
allocation and reconstructs arrays, coverage, continuation and memory evidence.
Every report, including a successful diagnostic, has `authorizes_training=false`.
There is no automatic winner selection or production dispatcher in this package.

## Commands on sporcsubmit

Commit/push/pull the reviewed new files first. Preparation rejects dirty/missing
diagnostic dependencies. These commands are separate; preparation queues nothing.

```bash
cd /home/ryreu/atlas/Fresh_check
AXIAL_BASE="$PWD/checkpoints/part_ev_measurement_axial_sporc/axial_s101_mass_v1"
AXIAL_DIAG="$PWD/diagnostics/axial_checkpoint_health_a100_20261223_v1"

bash sbatch/submit_part_ev_axial_speed.sh --mode plan \
  --base-run "$AXIAL_BASE" --output "$AXIAL_DIAG"

bash sbatch/submit_part_ev_axial_speed.sh --mode prepare --reviewed \
  --base-run "$AXIAL_BASE" --output "$AXIAL_DIAG"

# Exactly one diagnostic job; no production or evaluation chain.
bash sbatch/submit_part_ev_axial_speed.sh --mode submit --reviewed --output "$AXIAL_DIAG"

bash sbatch/submit_part_ev_axial_speed.sh --mode status --output "$AXIAL_DIAG"
bash sbatch/submit_part_ev_axial_speed.sh --mode review --output "$AXIAL_DIAG"
```

If the acknowledgement is unknown, inspect the exact recorded request and owned
scheduler job, then explicitly reconcile its actual ID; never rerun preparation
on the same output or create a duplicate job to work around an unknown intent:

```bash
bash sbatch/submit_part_ev_axial_speed.sh --mode reconcile --reviewed \
  --output "$AXIAL_DIAG" --job ACTUAL_DIAGNOSTIC_JOB_ID
```

## Local verification and remote limits

Local verification used Python 3.14.3 / Torch 2.12.1 CPU. Across the final suites,
32 new non-distributed tests passed: constructor/parameter identity, active
dropout/gradient/RNG/BN parity, independent FP64 equations and all derivatives,
finite-state truth tables/scalar reads, real populated Ranger/scaler/private-stream
disk restoration, full-global-batch CPU timing with separately profiled witnesses,
raw-review rejection, real Git freezing/cold source closure, Slurm request/auth
reconstruction, unknown/pending acknowledgements and environment-preflight failure.
The 31-test combined run passed in 110.49 seconds; the added environment check
and affected protocol/review suite passed together (15 tests, 23.17 seconds).
The final immediate-restoration serial tests passed (3 tests, 87.36 seconds).

One additional **real two-process Gloo test passed in 229.41 seconds**, exercising
all six programs, genuine coordinated overflow before unscale, full native
Ranger/RAdam/Lookahead and both private states, two disk-restored tails, exact
serialized/immediate restoration and bounded later trajectories. CPU uses the
already declared differentiable SyncBN equation adapter; this is not native CUDA
SyncBatchNorm evidence. Five existing axial model/pipeline regressions also
passed (8.58 seconds), including unchanged initialization/nested checkpoints,
raw-admission rejection and duplicate/unknown production-submission protection.
There are 38 distinct passing tests across these scopes; repeated subset runs
are not additional independent tests.

The initial serial continuation check failed because the new synthetic harness
captured its private generator before the next-batch witness prefetched. Capture
now records the witness first, then the resulting generator; replay uses the
same ordering. The exact comparison was retained, not relaxed. A prototype
direct import of the shared runtime template also failed; the implementation
now instantiates the correctly bound original port template in an independent
context. These were diagnostic engineering issues, not architecture results.

Python 3.10 syntax checks passed for all 18 new Python files. Both Bash wrappers
passed Linux-newline and Bash syntax checks. Runtime testing under Python 3.10
was unavailable because the earlier local secondary environment is absent; no
environment was created or modified. Actual SPORC interpreter/package identity
is checked before submission and again in the worker. Torch JIT deprecation and
single-cycle profiler warnings were observed; no policy was changed for them.

Actual A100 throughput, transient peaks, synchronization savings, full-size
CUDA profile/restart results and production benefit remain unmeasured. Remote
account/QoS/storage/Slurm feasibility is pending the explicit submission preflight.
Actual ROOT loading, validation transactions and full-run feasibility still need
the original complete admission benchmark after an execution is chosen. No jobs
were submitted during implementation, and no independent test data was opened.

The fresh initial-state digest must match the original benchmark. The
complete-state codec additionally binds the non-tensor checkpoint program,
health backend, policy digest and exact diagnostic request digest. A payload
cannot be restored through a different execution program merely because its
parameter shapes agree. Actual CUDA payloads require the request binding;
unbound CPU-only unit fixtures cannot become production authority.
Both immediate restored payloads are retained: CPU review independently compares
every serialized field exactly with the split payload instead of trusting an
`exact_immediate_restore` flag. Later restored endpoints retain the original
bounded model/Ranger and exact private-state comparisons.
