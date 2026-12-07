# Per-jet adaptive regression — independent Tigris campaign

Implementation of [the scientific plan](../part_ev_state_compare/PER_JET_ADAPTIVE_REGRESSION_PLAN.md).
One fresh seed-101 candidate, not an additional mandatory control training.
The full, noncompact, all-eight LW State-EV backbone remains present.

## Scientific contract

- Native LW State-EV: **2,327,462 parameters**. Candidate: **2,425,610**,
  adding 98,148 parameters in 28 independently registered tensors.
- Pure per-jet stages after constituent blocks 4 and 6. Native pair embedding,
  eight constituent blocks, layerwise biases, State-EV branches and class blocks
  execute in their original order. No selected relations or compact substitute.
- Normalized contextual states produce 16-dimensional bounded keys,
  32-dimensional normalized values and bounded positive weights
  `(1 + 0.5*tanh(score))/n`. The intercept is penalized. Ridge is learned per
  stage as `0.05 + 0.45*sigmoid(rho)`, initialized to 0.1.
- One 17-by-17 Cholesky factorization per jet; a stacked solve obtains fit and
  leverage. PRESS deletion keeps original weights, count and ridge fixed.
  Independent direct row-deletion/general-solve oracles verify values and
  gradients. No inverse, QR, fit cache, jitter-altered fit or silent solver fallback.
- Predictions, innovations, their product, leverage, count and energy summaries
  feed a 100-to-128 fusion and zero-initialized FP32 residual output. Support
  `(n-1)/(n+3)` suppresses one-particle corrections. All computation still runs
  when residual outputs are zero. Failed health flags invalidate logits before
  backward or an optimizer update.
- Native/learned projections use the existing FP16 AMP training path with FP32
  masters. Normalization, sufficient statistics, factorization, solve, deletion,
  fusion features and the output projection are FP32. Validation is FP32.
- Deleted target rows are directly excluded from the fit. Contextual backbone
  states are **not statistically independent** of their own particle. Values and
  innovations are learned views, not new measurements or a causal inference claim.
- Batch **512**, **1,000,000 attempted updates**, **50 checks**, 20,000 attempts
  between checks, 1,280,000 validation events per check. Complete native Ranger
  arithmetic, schedule and skip accounting; no early stopping or extra objective.

The ridge core has leading forward arithmetic approximately
`2*N*D^2 + 4*N*D*V + 2*D^2*(V+N) + D^3/3`, with `D=17,V=32`,
plus leverage, elementwise operations and learned projections. This is neither
total model FLOPs nor backward FLOPs. Tiny active profiles expose the separate
native/views/statistics/Cholesky-solve/deletion/fusion/backward/optimizer scopes
and explicitly list profiler omissions. The native attention remains quadratic.

## Pipeline and admission

```text
prepare → benchmark → summary → dispatch
                                  └→ candidate train → full-5M validation → report
```

Summary runs after any benchmark termination, but exits nonzero unless the raw
evidence passes. Dispatch depends on successful summary and independently
rederives admission. Slurm `COMPLETED` alone is never sufficient.

Prepare uses CPU, hashes existing train/validation data, validates the pinned
Weaver source, records canonical environment distributions and native initialization,
and constructs no production initialization from probe weights. Independent test
files are not inspected. No C++ selected backend or dataset copy is needed.

The disposable GPU benchmark compares native LW State-EV and the candidate,
each freshly seeded. For each: 20 warmup + 4,200 measured real-stream updates,
four 1,000-update windows plus 200 updates; full-128 batch-512 active stress;
128k streaming validation; FP32 full-128 inference/latency. Candidate probes
also measure real finite-file predictions, full-state disk roundtrips and a
synthetic 5M-logit metric reduction in an isolated CPU process, also checked
against the report job's 8-GiB host allocation. Synthetic predictions never stand in for
measured training or validation throughput.

Mandatory gates include independent regression/deletion/gradient oracles,
zero-output native identity, active full-model oracle parity, native State-EV
gradients, multiplicity/mask/permutation/exception tests, sensitive precision,
16 successful learning updates, populated seven-update repeat/disk/resume trials,
exact serialization, bounded later trajectories, actual ROOT stream replay and
private loader generator continuation, transactional retention, finite state,
AMP skips below 5%, GPU allocated/reserved and host memory below 90%, complete
profiling and measured storage/runtime. No tolerance changes on failure.

Resources: one **GH200**, native BatchNorm, 12 CPUs and 128 GiB for GPU jobs.
Prepare: 2h CPU/8 CPUs/64 GiB. Benchmark: 5h30 GPU (5h internal work ceiling).
Summary: 15m CPU/2 CPUs/4 GiB. Dispatch: 30m CPU/2 CPUs/4 GiB.
Report: 1h CPU/2 CPUs/8 GiB. Only admitted evidence sets train/evaluate walltime.

Training estimate: slowest measured real-stream seconds per attempted update,
plus 500 times 128k validation duration, 1,102 complete restart writes, 51 weights
writes and cold start, then 30% margin. Evaluation includes finite readers,
prediction I/O, weight loading and one full-population metric reduction.
Limits default to 480h training / 24h evaluation and must also fit **live** Slurm
limits. Infeasible estimates fail; they are never clamped. Queue delays, future
replay and unmeasured stalls remain exclusions, not invented throughput gains.

## Queue on Tigris

First commit/push these new files locally, then on Tigris:

```bash
REG_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_regression/regression_$(date -u +%Y%m%dT%H%M%SZ)"
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  printf 'Campaign: %s\n' "${REG_ROOT}"

  bash sbatch/submit_part_ev_regression.sh \
    --mode plan --platform tigris --output "${REG_ROOT}"

  bash sbatch/submit_part_ev_regression.sh \
    --mode pipeline --platform tigris --output "${REG_ROOT}" --reviewed

  squeue --me -o '%.18i %.36j %.12T %.12l %R'
)
```

This initially submits four jobs: prepare, benchmark, summary and dispatch.
After passing admission, dispatch automatically submits one train/evaluate/report
chain. Existing SPORC/Tigris queues are not cancelled, linked or changed.
There is no concurrency cap involving other experiments.

The fixed existing interpreter is
`/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python`.
Aliases are compared by resolved executable identity. Workers run frozen source,
not the checkout, so subsequent pulls cannot change an admitted experiment.
Relevant executable changes must be committed before freezing. A preview on a
non-Tigris host is read-only and cannot establish GPU/environment admission.

For benchmarks **without** automatic production, use `--mode benchmark` instead
of `pipeline`, without `--reviewed`. After inspecting evidence, explicitly submit:

```bash
bash sbatch/submit_part_ev_regression.sh --mode review --output "${REG_ROOT}"
bash sbatch/submit_part_ev_regression.sh --mode dispatch --output "${REG_ROOT}" --reviewed
```

Review/status always use the same frozen campaign, not a replacement environment:

```bash
bash sbatch/submit_part_ev_regression.sh --mode review --output "${REG_ROOT}"
bash sbatch/submit_part_ev_regression.sh --mode status --output "${REG_ROOT}"
```

Status displays committed check results, last logged attempted update and percent
to the next 20k boundary. Reaching the boundary is **not** validation completion;
validation has no live percentage. It reads no checkpoint/data payloads.

## Restart, publication and storage

One long allocation is requested, not a hidden segmented chain. Cooperative
TERM/USR1 warning or deadline checkpoints at a complete attempted-update boundary
and exits nonzero, blocking dependent evaluation. The 15-minute shutdown margin
also covers stopping validation/replay. A hard kill can roll back to the latest
committed state; there is no claim that an interrupted write is recoverable.

State includes ordered model/optimizer registration, all Ranger moments/cache,
Lookahead slow weights/counter, scaler, Python/NumPy/CPU/CUDA RNG, native trimming,
all named module modes, private loader generators, attempted/success/skip counters,
committed train/val cursors, selected provenance and validation transactions.
Recreate/replay raw streams **without** model work, check loader-generator state,
then restore RNG/modes before the next model operation. Replay uses allocation
time and may be expensive late in training. Completed budgets finalize without
replaying streams if a crash occurred before the final marker.

An atomic authenticated pointer commits restart **and** validation selection.
Two complete restart generations and their referenced selections are retained;
an incomplete newer selection/check is not committed. Reclamation touches only
known, proven-unreferenced files inside this output. Corrupt latest state never
silently falls back. Only a reviewed explicit previous-generation operation may
abandon it. Exact restoration and tolerance-bounded later trajectories are
different checks, both required.

Once all old chain jobs are terminal, explicit recovery is:

```bash
bash sbatch/submit_part_ev_regression.sh --mode resume --output "${REG_ROOT}" --reviewed
# Only after auditing a corrupt latest generation:
bash sbatch/submit_part_ev_regression.sh --mode resume --output "${REG_ROOT}" --reviewed --use-previous
```

Resume rejects live/unknown jobs and concurrent controllers, never resets a
partial run or switches to best weights for training. At most eight reviewed
resume tails are permitted to bound logs/metadata; no automatic retry loop exists.
If training is complete, recovery queues only the missing evaluation/report tail.
An already completed report creates no additional allocation.

Submission writes an unknown intent **before** calling sbatch. Ambiguous responses
halt further submission. Do not delete the journal and retry. Inspect Slurm; an
explicit known job can be adopted only after its user, account, output/error paths
and exact SubmitLine match this intent:

```bash
bash sbatch/submit_part_ev_regression.sh --mode reconcile --output "${REG_ROOT}" \
  --journal production --phase train --job ACTUAL_JOB_ID --reviewed
bash sbatch/submit_part_ev_regression.sh --mode dispatch --output "${REG_ROOT}" --reviewed
```

The second command submits only an authenticated missing production tail, never
another train. If Slurm no longer exposes a verifiable job record, reconciliation
fails rather than guessing. Preparation-pipeline ambiguities require inspecting
that pipeline; a new output is not permission to duplicate a still-running job.

Initial owned budget is approximately **3.07 GiB + shared 4 GiB reserve = 7.07 GiB**.
It includes two restart generations plus a temporary, bounded selected/final
weights, one set of 5M prediction chunks, 2 GiB disposable probes, 256 MiB source,
256 MiB logs and 64 MiB metadata/scratch. Serialization sizes are measured.
Only authenticated completed output categories reduce remaining obligations;
arbitrary files cannot pay down future writes. Foreign speculative reservations
are advisory. No old environment, dataset or campaign is deleted. Checkpoints,
predictions and source remain in this campaign only.

## Evaluation and verification boundaries

The first highest accuracy among all 50 checks selects one whole-model payload.
Final FP32 evaluation covers all fifty 100k validation files with finite readers,
resumable authenticated chunks and no permanent merged prediction copy. Reports
include accuracy, macro OVO/OVR AUC, confusion, native class-wise rejection
working points, threshold/passing counts, conditional counting intervals,
inventory/hashes, runtime and skip/replay accounting. Zero background survivors
are not a precise infinite rejection. An absent comparator is explicitly
unavailable; no historical number is invented.

Full 5M validation overlaps checkpoint selection and is **not independent test**.
The independent 20M test split remains unopened. Optional matched controls and
scientific ablations in the plan require separate explicit authorization; this
launcher cannot silently add them. No classification improvement is promised.

Local CPU tests cover independent deleted-fit/gradient oracles, full-model native
and active parity, checkpointed backward/boundaries, populated Ranger roundtrip
trajectories, crash injection, validation recovery, evidence rejection and fake
Slurm/source-freezing paths. The isolated local runtime uses PyTorch 2.10 CPU /
Python 3.10 / Weaver 0.4.17. It does **not** establish GH200 FP16 behavior, real
ROOT throughput, live account/QoS limits, peak GPU memory or remote restart parity.
Those remain mandatory remote benchmark gates before production.

```powershell
$regression_tests = @(rg --files tests -g 'test_part_ev_regression_*.py')
& .tmp/regression-py310/Scripts/python.exe -m pytest @regression_tests -q
```

No jobs have been submitted as part of implementation.
