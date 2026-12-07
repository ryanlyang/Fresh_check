# Factorized many-particle messages — independent Tigris pipeline

Implements the primary [scientific specification](../part_ev_state_compare/FACTORIZED_MANY_PARTICLE_INTERACTIONS_PLAN.md).
One candidate training, not an automatically added control or ablation campaign.
Existing campaigns, environments, data and queues are not changed.

## What is implemented

Full noncompact all-eight LW State-EV: **2,327,462** native parameters.
Candidate: **2,449,014** parameters, adding **121,552** in fourteen tensors.
The first six native state helpers remain query-64; blocks 7/8 use fused query-16
helpers. Native rank 32, eight heads, ordinary EV, all native State-EV terms,
layerwise biases, class attention, FFNs, dropout and original classifier remain.

Each selected state object is upgraded by identity, preserving native parameter
names, relative registration order and cache identity. No copied transformer
forward, global patch, selected relations or compact substitution. Four standard
inputs and whole-model deployment/reload remain supported.

The existing directed pair feature `r_ij` is computed once per tile and shared
between the original state pooling and the new head. A biased 32→96 projection
creates three independent tanh role slices A/B/C of width 32. A biased 32→8
projection produces head-specific bounded weights, independent of native
attention/dropout probabilities. Only valid, nonself senders are eligible.

FP32 sufficient statistics implement ordered, mutually distinct sender products:

```text
N_AB = mu_A*mu_B - sum(pi^2*A*B)
Z_2  = b1^2 - b2
N_ABC = ((mu_A*mu_B)*mu_C - s_AB*mu_C) - s_AC*mu_B - s_BC*mu_A + 2*t_ABC
Z_3   = ((b1*b1)*b1 - (3*b1)*b2) + 2*b3
```

Here `b_k=sum(pi^k)` uses the actual accumulated weights; all normalizer
derivatives remain present. Conditional means divide only on available orders;
guarded denominators precede division. Unsupported outputs and derivatives are
zero. Signed means are not clamped; there is no factorial division, epsilon-
altered conditional mean or replacement with products of first-order means.
High-order reliability is separately `Z/(Z+0.001)`, not a failure fallback.

Both raw and non-affine RMS-normalized views (epsilon `1e-4`) are scaled by
role-family count and reliability. Bias-free head readouts have shapes
`[8,16,192]`, `[8,16,192]`, `[8,16,64]`. Their six raw/normalized contractions sum
left-to-right in FP32, then cast only the final addition to native state-head
dtype, before the unchanged native message output projection.

Native construction happens first. Each head uses an isolated SHA-derived CPU
RNG scope, Xavier factor weights, zero factor bias, zero scores and zero
readouts. All computations execute at zero output; failed pre-tanh/source/
support/precision health cannot hide behind identity initialization. No new
loss, normalization parameters, stochastic operations or learned support policy.

Construction orders 1/2/3 are nominal receiver-inclusive 2-/3-/4-body
descriptors. They are not connected cumulants, a complete interaction basis,
strict raw-particle body-degree bounds, or IRC-/Lorentz-equivariance claims.
Contextual states and normalized distributions already depend on the whole jet.
Performance and mechanism novelty remain empirical questions, not promised gains.

## Engineering decisions and numerical checks

- Native FastStateMessage arithmetic and pooling remain in the fused helper.
  Explicit graph-connected source arguments and global-offset eligibility masks
  make backward recomputation safe after outer pair caches clear. One pure
  non-reentrant checkpoint per state tile; no redrawn dropout or nested subtiles.
- Head summaries are returned as detached tensors through the checkpoint, then
  aggregated **outside** it. The default head interface remains `(message,flags)`;
  its internal `summarize=True` also returns bounded summaries. No module state,
  pair cache or duplicated observer updates are introduced by recomputation.
- Bounded per-head M/Z/rho/descriptor/correction/native norms and parameter
  gradient norms are logged every 1,000 attempts; progress every 100. Accounted
  overflow diagnostics use explicit nulls, never non-JSON infinities.
- Normalization, weight powers, reductions, cancellation, means, reliability,
  RMS and direct tensor contractions are FP32. Native/factor/score linears use
  native FP16 AMP during training; evaluation is FP32. Pure double-input tests
  retain FP64. Actual module/function outputs and direct contractions are observed
  per block, including the ten native functional MHA output projections.
- Independent explicit ordered enumeration is restricted to N≤6. Production
  never creates constituent-triplet/quadruplet tensors, sender-pair attention,
  expanded head/factor banks or persistent role/moment caches. Products and
  readouts are streamed; autograd overlap is still measured, not assumed free.
- Candidate/native zero-extension proofs activate native State-EV and compare
  query-64 and execution-only query-16 controls. Active proofs compare explicit
  enumeration, query-16/query-64 and checkpointed/uncheckpointed gradients.
  All fourteen new tensors, thirty-two native state tensors and every independent
  bias head are checked separately. No tolerance widening after a failed probe.

The full-N=128 added forward arithmetic subtotal is **364,904,448 FLOPs/jet**
for factor/score projections, seven weighted reductions and readouts only.
It excludes native computation, elementwise/nonlinear operations, checkpoint
recomputation and backward. Profiler summaries state their omissions. Neither
number is a total-model FLOP count or a promised runtime ratio.

## Pipeline, resources and admission

```text
CPU prepare → GH200 benchmark → CPU summary → CPU dispatch
                                              └→ candidate train → evaluate → report
```

`pipeline --reviewed` queues prepare, benchmark, summary **and dispatch together**.
Summary runs after any benchmark termination, but exits nonzero unless semantic
admission passes. Dispatch depends on successful summary and independently
rederives admission before automatically submitting the one production chain.
No manual post-benchmark submission is required. Slurm completion alone cannot
authorize training; failures block the downstream chain.

Prepare hashes existing official train/val file contents/headers and preprocessing,
checks exact initialized inventories and canonical environment distributions,
and performs real CPU capability/autograd checks. Independent test files remain
unopened. No environment installation, C++/Triton build or dataset copy is needed.

The benchmark executes disposable native and candidate timing arms sequentially:
20 warmup + 4,200 measured real-stream attempts, windows `[1000,1000,1000,1000,200]`;
full-128/batch-512 active training stress (10+40 attempts); FP32 128k validation;
full-128 inference (batch 256, 10+20 forwards; batch 1, 10+100); strict state/weight
I/O; one finite 100k validation file; isolated synthetic 5M CPU metric timing.
Neither timing arm initializes production or authorizes another full control.

Mandatory evidence includes tuple and gradient oracles, native/active identity,
global-offset/mask/support/boundary/permutation checks, FP32/AMP tile equivalence,
observed precision, sixteen successful learning updates, controlled CUDA scaler
overflow/next-update behavior, seven-update populated Ranger restart trials,
actual ROOT train/val cursor replay, transaction crash/retention proofs,
complete profile scopes, measured I/O sizes and memory/runtime limits.
Missing, incomplete, corrupt or failed evidence blocks production.

Target: one GH200, native BatchNorm, 12 CPUs / 128 GiB, two data workers and
four Torch/OMP/MKL threads. Existing interpreter:
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`.
Prepare: 2h CPU/8 CPUs/64 GiB. Benchmark: 5h30 GPU, 5h internal work ceiling.
Summary: 15m CPU/2 CPUs/4 GiB. Dispatch: 30m CPU/2 CPUs/4 GiB.
Report: 1h CPU/2 CPUs/8 GiB; metric memory is separately checked for that limit.
CPU phases explicitly hide GPUs; GPU workers retain Slurm's allocated visibility.

Full production is fresh seed 101, batch 512, **1,000,000 attempted updates**,
**50 validations** of 1,280,000 events every 20k attempts, native Ranger/LR/CE,
no early stopping or replacement of skipped attempts. Checks are not full 100M
dataset epochs. Train/validation streams remain continuous and independent.

Both GPU peaks must be ≤90% of physical memory, host peak ≤90% of allocation,
and measured skips <5%. Train walltime uses the slowest measured window plus
500×128k validation, 1,102 restart writes, 51 selected-weight writes and cold
startup, then 30% margin. Evaluation includes finite readers, prediction I/O,
weight load and full metrics without double-counting metrics. Default ceilings
480h train / 24h evaluation are also bounded by live Slurm/account/QoS limits.
Infeasible evidence stops production: no walltime clamp, removed order, smaller
batch/rank, extra truncation, CPU fallback or hidden segmented training.

## Queue on Tigris

Commit/push the new files first. On Tigris:

```bash
MB_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_manybody/manybody_$(date -u +%Y%m%dT%H%M%SZ)"
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  bash sbatch/submit_part_ev_manybody.sh \
    --mode plan --platform tigris --output "${MB_ROOT}"

  bash sbatch/submit_part_ev_manybody.sh \
    --mode pipeline --platform tigris --output "${MB_ROOT}" --reviewed

  squeue --me -o '%.18i %.36j %.12T %.12l %R'
)
```

After the benchmark, optionally inspect; production submission is already automatic:

```bash
bash sbatch/submit_part_ev_manybody.sh --mode review --output "${MB_ROOT}"
bash sbatch/submit_part_ev_manybody.sh --mode status --output "${MB_ROOT}"
```

For benchmarks only, replace `pipeline` by `benchmark` and omit `--reviewed`.
Subsequent production then requires explicit `--mode dispatch --reviewed` on
that same output. `plan/review/status` do not submit jobs. Status reads committed
metadata and the last logged update, not checkpoint/data payloads. Reaching a
20k boundary means validation is pending, not completed; no live validation
percentage is invented. Stale logs and queue/replay/stalls are not progress.

Relevant executable source must be committed. The launcher archives a clean
commit and checks complete file inventory, path/interpreter ownership and source,
science, environment, data and runtime identities. Later pulls cannot change
queued workers. Outputs are isolated direct children of `part_ev_manybody`.
No old job is cancelled, linked or updated.

## Restart and storage

Latest checkpoints contain complete Ranger moments/cache, ordered Lookahead slow
weights/counter, model/BN, scaler, Python/NumPy/CPU/CUDA RNG, module modes/native
AMP flag, trimming counters, private loader generator state, attempted/success/
skip counts, committed stream cursors, selected provenance and phase/timers.
There are no per-jet fitted artifacts. Exact restoration and bounded later
trajectory comparisons are distinct mandatory checks.

Two restart generations plus an atomic temporary are retained. An authenticated
atomic pointer commits validation and selection; pending files cannot count as
a completed check. Both generations' referenced selected payloads remain until
unreferenced. Final weights are an exact byte copy of the selected payload.
Completion requires all 1M attempts and fifty committed checks, not job exit.

One long allocation, 900-second GPU warning, cooperative stop/checkpoint and
nonzero exit on incomplete training. No automatic retry/requeue. Recovery replays
raw batches without model work and then restores saved RNG/modes; late replay can
be expensive and consumes allocation time. A completed schedule finalizes without
replaying streams after a completion-marker crash.

All old owned jobs must be terminal and audited before explicit recovery:

```bash
bash sbatch/submit_part_ev_manybody.sh --mode resume --output "${MB_ROOT}" --reviewed
# Only for an explicitly audited corrupt latest generation:
bash sbatch/submit_part_ev_manybody.sh --mode resume --output "${MB_ROOT}" --reviewed --use-previous
```

Resume never starts over or trains from best weights. Locks prevent overlapping
controllers/trainers; eight reviewed resume tails cap log/metadata growth.
Unknown sbatch acknowledgements retain durable intents and halt further submit.
Do not delete a journal and retry. Known Slurm jobs can be explicitly reconciled
only after user/account/exact SubmitLine/output paths match, using
`--mode reconcile --journal production --phase train --job ACTUAL_ID --reviewed`.
Reviewed dispatch can then finish only the missing tail, never another train.

Initial budget is approximately **3.074 GiB owned + 4 GiB reserve = 7.08 GiB**.
It includes two full states plus temporary, at most four selected/pending/final
weights, one set of 5M prediction chunks, 2 GiB probes, 256 MiB frozen source,
256 MiB logs and 64 MiB metadata/scratch. Actual serialization/source sizes are
measured; unknown files cannot pay down future obligations. Other campaigns'
speculative reservations are advisory. Only proven unreferenced files in this
campaign may be reclaimed. No environment/data/old campaign deletion occurs.

Final FP32 evaluation uses all fifty finite 100k validation files, workers=0,
authenticated resumable chunks and balanced 5M totals. Reports retain complete
learning history, accuracy, macro OVO/OVR AUC, confusion, all declared class-wise
QCD rejection working points, passing counts/conditional intervals, architecture,
chunk/precision/runtime identities and allocated GPU-hour accounting. Undefined
zero-survivor rejection is not precise infinity. Comparison is explicitly
unavailable without an authenticated compatible control; no new training is added.
Full validation overlaps checkpoint selection and is **not independent test**.
The independent 20M split remains sealed without later explicit authorization.

## Local verification versus remaining remote evidence

Local CPU PyTorch 2.10 / Python 3.10 / Weaver 0.4.17 tests exercise independent
FP64 enumeration/gradients, FP32 cancellation, native/active model identities,
tile/checkpoint equivalence, strict reload, overflow accounting, actual populated
Ranger continuation, transaction crashes, evidence rejection, fake Slurm and
frozen dependency closure. Synthetic admission fixtures are clearly labeled and
cannot authorize production. Existing local/RC environments were not modified.

Actual GH200 FP16/kernel behavior, allocated/reserved memory, ROOT streaming,
filesystem performance, CUDA restart parity and live account/QoS acceptance
remain **remote-only**. The benchmark must pass them before automatic production.
No GPU pass or expected classification gain is claimed by local tests.

```powershell
$manybody_tests = @(rg --files tests -g 'test_part_ev_manybody_*.py')
& .tmp/regression-py310/Scripts/python.exe -m pytest @manybody_tests -q
```

No jobs were submitted during implementation.
