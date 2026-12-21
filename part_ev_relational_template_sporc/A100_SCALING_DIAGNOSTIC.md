# Compiled relational solver: two versus four A100s

Declared 2026-12-20 after authorization to benchmark both configurations.
This is a separate disposable benchmark. It cannot submit production, open
independent test data, resume a campaign or alter existing jobs/environments.

## Allocation and matched computation

One **60-minute**, same-node SPORC `tier3` allocation requests **four A100s,
16 CPUs and 128 GiB host memory**, using the account and existing Python
interpreter recorded by the original SPORC relational campaign. It runs two
separate `torchrun` invocations in order: two processes, then four processes.
The second starts only after the first exits successfully. The four GPUs remain
reserved during both arms; the two-process arm uses the first two. This keeps
the host and physical GPU pool fixed instead of comparing different node types.
Scheduling wait is separate from measured execution time.

Global batch remains **512**, with local batches **256 / 128**. Both arms use
SyncBatchNorm, the original full all-eight State-EV backbone and relational head,
all eight outer updates and 32 attached sweeps, original checkpoint/recomputation
boundaries, FP16 autocast/FP32 masters and sensitive FP32/FP64 operations,
unweighted CE, complete Ranger and its unchanged attempted-update LR clock.
Only the qualified four compiled eight-sweep blocks replace the eager sweep
loop in memory. There is no shortened solver, detached gradient or compiler
fallback. Production modules and frozen source bytes are unchanged.

Use the archived complete two-A100 benchmark **22230452**, at
`checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_stressinput_singlealloc1`.
Its earlier 20-day resource rejection remains a rejection. Source manifests,
launch/preparation/benchmark identities, environment and recipe are checked;
neither benchmark weights nor checkpoint/prediction/ROOT payloads are opened.
Fresh seed-101 model state is reconstructed and checked against preparation.
The existing CPU-seeded active-route stress fixture is disposable and never
becomes production initialization.

The five fixed global **512 x 128** cases are ordinary, mixed multiplicity,
seam/tails, extreme slack and near symmetric. Generate each global input before
rank slicing and match its hash and initial/activated parameter hashes across
arms. Trimming is disabled for this capacity-controlled measurement. Each case
has ten warmup attempts, three synchronized ten-attempt windows and an additional
profiled attempt for ordinary/mixed cases. This is synthetic resident compute;
rank dropout and optimizer trajectories across world sizes need not be identical.

## Required evidence

Before timing, every rank repeats independent FP64/FP32 sweep value/gradient
qualification through length 128 and eager-versus-compiled full-model FP32/AMP
qualification at lengths 3 and 7. All **309** parameter-gradient tensors remain
required under the existing tolerances. Distributed compiled local gradients
are compared with eager global-mean gradients. Unequal-population SyncBatchNorm
checks use populations **[3,5] / [1,2,3,2]**, including input/affine gradients and
running statistics. A successful tiny Ranger update followed by rank-zero
overflow must produce a joint skip and exact model/optimizer preservation.

Actual allocation checks require one host, four distinct CUDA GPU UUIDs, the
correct rank/device mapping, matching A100/runtime identities and working NCCL.
Both arms must use the same allocation and GPU pool. The host compiler is the
existing x86 Spack GCC/G++ 13.2.0 pair verified by the user on 2026-12-20; its
absolute paths, binary hashes, version and target are pinned in
`scripts/part_ev_relational_a100_compiler.py`. No compiler/package installation,
module manipulation or transport workaround occurs.

Compiler imports/code generation must succeed in the allocation. Caches are
separate for all six world/rank combinations. One compiler thread per process
limits concurrent host compilation; two Torch/OMP threads per rank remain fixed
between arms. Compilation is permitted only in qualification/warmup. Missing
compiled execution, compilation during measurement/profile, unsettled final
warmups, measured/profiled skips, nonfinite loss/gradients, replica state/clock
disagreement or reservation above 90% of device memory invalidate a result.
Outside timing, check the complete final model/buffer, Ranger and scaler states
for finiteness, including corruption introduced by the last optimizer update.
Report the slowest window across ranks, not average rank throughput. Aggregate
profiles are outside timing windows; their inclusive scopes overlap.

The new pair has one shared **1-GiB** source/report/compiler-cache allowance and
a **4-GiB** free-space reserve. The larger allowance accommodates six rank caches;
it changes no existing campaign's storage policy. Per-rank JSON remains bounded
at 32 MiB. Raw rank reports must match gathered records and their file hashes.
Before comparing, reconstruct the two-rank summary from both raw reports.
Partial/killed allocations or missing/failed ranks cannot publish a completed
comparison. Failure metadata and partial histories are retained where possible.

## Runtime projections and their limits

Each summary reports measured per-case seconds per attempted update and a
**conditional** full-training projection. The latter combines the worst new
synthetic compute time with authenticated **historical two-A100** loading,
validation, checkpoint and startup/audit costs. Preserve 1,000,000 attempts,
50 committed 1.28M-jet checks, 1,105 restart writes, 51 selected-weight writes,
the **1.30 margin**, shutdown allowance of at least **900 seconds**, and upward
minute rounding. Report allocation days and GPU-hours for both configurations.

New real-stream/trimming behavior, four-rank loader/recovery state, production
compilation/startup and health instrumentation, contention, validation and I/O
costs remain unmeasured.
Qualification/warmup durations are reported separately. A conditional
`under_20_days` flag is arithmetic under those assumptions, not admission.
This diagnostic does not establish a four-GPU production implementation or
checkpoint-transfer permission. Any adoption needs separate reviewed software
and a complete fresh end-to-end admission benchmark. No extra full reference
training or scientific hyperparameter search follows automatically.

## Queue and inspect

**Worker environment correction (job 22237058):** the `v2` allocation stopped
in the first arm's setup, before NCCL initialization, numerical qualification
or timing. The worker rejected every `NCCL_`/`TORCH_NCCL_` setting, but
[PyTorch 2.13's torchrun agent](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/elastic/agent/server/local_elastic_agent.py)
adds `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` when launching workers. This controls
error handling rather than transport selection. The parent still clears all
NCCL-related settings. Workers now require exactly that one key/value; missing,
changed or additional settings, including all transport overrides, are rejected.
Raw observed settings and validation status are retained per rank, including
on failure, and independently checked during summary reconstruction. Setup
phase markers now distinguish environment, compiler, archive and GPU setup.
Use fresh `v3` output below and preserve `v1`/`v2`. No existing snapshot or job is
edited, and no architectural, numerical, timing, resource or training rule moves.

**Submission-preflight import correction (2026-12-20):** the initial `v1`
attempt stopped at `Worker imported live checkout instead of frozen source`,
before any `sbatch` submission. Python `-c` placed the current checkout before
the frozen archive despite `PYTHONPATH`. The probe now explicitly puts the
authenticated archive first on `sys.path`, before Torch/project imports, and
still executes `load_launch(..., worker=True)` and environment/source checks.
The source guard remains mandatory. Preserve the failed `v1` metadata and use
the fresh directory below. No job cancellation, environment change or
modification of an existing frozen diagnostic is needed. Resources, numerical
requirements, computation and production prohibition are unchanged.

Commit/push locally, then run in the **sporcsubmit shell**:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only

REL_PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
REL_CAMPAIGN=checkpoints/part_ev_relational_template_sporc/relational_2a100_s101_stressinput_singlealloc1
REL_DIAG=diagnostics/relational_a100_2v4_compiled_20261220_v3

"$REL_PY" -B scripts/submit_part_ev_relational_a100_scaling.py \
  --campaign "$REL_CAMPAIGN" --output "$REL_DIAG" --submit

squeue --me -o '%.18i %.38j %.12T %.12M %.12l %R'
```

Omit `--submit` for a read-only preview: no directory, scheduler call or remote
preflight is created. Submission freezes a fresh directory, verifies compiler,
actual archived environment, storage, four-A100 inventory, partition walltime
and `sbatch --test-only` account/QoS/request admission **before** submitting one
job. Actual GPU/NCCL/codegen gates remain pending until allocation execution.
An existing output or unknown acknowledgement blocks blind retries; inspect
the intent, acknowledgement and accounting rather than submitting again.

Successful results are `world_2_summary.json`, `world_4_summary.json` and
`comparison.json`, with six `world_<world>_rank_<rank>.json` reports. Logs are
`world_2.out/.err`, `world_4.out/.err` and `a100_pair_<job>.out/.err`.

```bash
cat diagnostics/relational_a100_2v4_compiled_20261220_v3/comparison.json
```

All outputs retain `authorizes_training=false` and `production_submission=false`.
Local software checks do not establish actual A100/NCCL correctness or speed.

## Local verification

**94 tests passed**, with five upstream warnings, in 94.31 seconds. Coverage
includes actual CPU AOT forward/backward and all 309 model gradients, unchanged
finite-program/checkpoint behavior, both factory normalization conversions,
six isolated caches, generated Bash syntax/frozen stdlib help, source/recipe
rejection, preflight-before-submission, durable ambiguous-intent handling,
four-rank evidence rejection, final-update corruption rejection,
raw-summary reconstruction and conditional-cost
arithmetic. Distributed controller packets are synthetic fixtures, not actual
four-GPU execution. Actual A100/NCCL/Inductor/SyncBN results remain pending.

```text
python -B -m pytest -q tests/test_part_ev_relational_a100_scaling.py tests/test_part_ev_relational_solver_execution.py tests/test_part_ev_relational_compiler_toolchain.py
```

Read-only inspection of the downloaded archive verified the launch/campaign/
benchmark/source-manifest metadata links and cost fields for job 22230452.
The estimator reproduces its old 29.81389-day allocation at the historical
training bound. Remote source bytes and current environment are reauthenticated
by submission/allocated-worker gates; this local check does not certify them.

After the import correction, **24 focused tests passed** in 15.14 seconds.
Real Python subprocesses reproduce current-directory shadowing with the old
probe, select the frozen package with the correction, and retain a deliberate
frozen source-closure rejection and its failure evidence. Existing source,
preflight ordering, unknown-intent, frozen-help and shell checks also pass.
This correction changes source selection during preflight only.

After the worker-environment correction, the complete A100 diagnostic suite
passed **86 tests**, with four upstream warnings, in 58.50 seconds. The installed
torchrun agent's real environment-construction method reproduces the injected
default for both world sizes; process launching is mocked, so these checks use
no sockets, GPUs or jobs. Missing/changed defaults, transport/debug overrides,
unchecked or forged summary settings, and failure before compiler/CUDA setup
remain rejected. CPU AOT/value/gradient, frozen-import, cost, report-reconstruction and
failure-record checks also pass. Actual NCCL and A100 timing remain pending.

```text
python -B -m pytest -q tests/test_part_ev_relational_a100_scaling.py
```
