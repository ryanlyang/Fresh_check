# Relational GH200 compute and scaling diagnostic

Declared 2026-12-16, before collecting these measurements. The user supplied
Tigris inventory: **128 nodes with `gpu:gh200:1`**, 36 CPU nodes and partition
`MaxTime=20-00:00:00`. Consequently two GH200s require **two nodes, one GPU and
one process on each**. This diagnostic prepares evidence for the conditional
two-GH200 fallback; it does not implement or admit distributed production.

The [reported single-GH200 cost](TIGRIS_RUNTIME_FEASIBILITY_1431309.md) remains
745.67 allocation hours against 480-hour limits. The required approximately
1.58x training throughput, holding other costs fixed, is a target, not a
prediction. No margin, resource ceiling, architecture or admission rule changes.

## Fixed experiment

The launcher authenticates the archived complete benchmark, launch, prepared
metadata and full source manifest from
`checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1`.
It copies only the diagnostic scripts into a fresh owned directory. Workers
import the model, fixtures, optimizer and dependencies from that archive, check
the recorded runtime environment and source boundary, and never modify it.
Source hashes establish identity; they do not turn the old cost rejection into
production admission. No ROOT/event or checkpoint payload is opened.

Two **30-minute** diagnostic allocations are submitted: one GH200, then two
GH200s dependent on successful completion of the baseline. Both use Tigris and
the archived account/interpreter, 12 CPUs and 128 GiB **per node**, with one task
and one visible GH200 per node. `srun` supplies distinct global ranks and local
rank zero; TCP rendezvous precedes actual NCCL communication. The two-node
worker rejects same-host replicas, mismatched GPUs/runtime, missing NCCL and
invalid topology. No transport override, environment install or extra dataset
copy is introduced. Existing jobs and campaigns are untouched.

Each allocation executes all five predeclared **global 512 x 128** fixtures:
ordinary, mixed multiplicity, seam/tails, slack extreme and near symmetric.
They use the archived corrected kinematic fixtures, the original full backbone
and relational head, all finite solver iterations, precision and checkpointed
gradients. One GPU has local batch 512; two GPUs have local batch 256. Trimming
is disabled in this fixed-capacity diagnostic. Single-GPU normalization is
native BatchNorm; two-node normalization is SyncBatchNorm. Inputs are generated
as one global batch before slicing, and their hashes must match across runs.

For each case, reconstruct fresh seed-101 parameters on CPU and verify their
hash against preparation. Apply the archive's existing `verification.activate`
fixture with a newly fixed CPU seed 101 **before device transfer**, identically
on both replicas. This makes zero-initialized State-EV/template routes active;
it is disposable correctness/timing state, not production initialization or a
claim about a mature trained trajectory. Slack extreme also retains the
archive's saturated delta/target fixture. Initial and activated hashes are
reported. No weights or optimizer payloads are saved or reused for production.

The computation is unweighted CE, complete Ranger, original attempt-index LR,
native FP16 autocast/FP32 masters/GradScaler and existing sensitive FP32/FP64
scopes. No clipping, scaled LR or auxiliary objective is introduced. Two-rank
gradients average equal local populations; an overflow on either rank skips
both optimizers. These disposable attempts do not add exposure to any candidate
production training.

## Evidence and limits

Before timing, require FP32 full-model global/local gradient agreement for
3- and 7-particle fixtures using the existing active-route tolerances
(values `2e-4/2e-5`, gradients `1e-3/2e-4`), including all 309 active parameter
tensors. Check actual SyncBN population/gradient/running-statistic agreement
for unequal rank counts 3/5 at `1e-4/1e-5`. A small CUDA linear/Ranger fixture
first takes a successful update, then injects rank-zero overflow and requires
both models and complete optimizers to stay exact. It is a coordination test,
not a substitute for later full-model continuation proof.

Per case: 10 warmup attempts and three synchronized windows of 10 attempts.
The last three warmups must settle; measured or profiled skips invalidate that
case. Retain every window and every attempt's loss, scale, skip, LR and
Lookahead counter. Report the slowest window across both ranks, not average
rank throughput. Require final model/buffer/Ranger/scaler replica agreement.
Record actual GPU/driver/runtime/node identities and unprofiled CUDA allocation
and reservation peaks; reject a reservation peak over 90% of device memory.

After timing, profile one additional CE/backward/Ranger attempt for ordinary
and mixed-multiplicity cases on each rank. Save all operator key averages with
CPU total/self and device total/self times, call counts and device types.
Shapes, stacks and tensor payloads are omitted. Nested inclusive scopes overlap
and must not be summed. Profiling does not replace measured windows. Operator
summaries, rather than potentially enormous raw traces, keep evidence bounded:
32-MiB JSON publication limit, 512-MiB diagnostic allowance and a 4-GiB free-space
reserve. Per-rank results survive a caught failure; absent summaries, killed
jobs or partial cases supply no successful scaling result.

Cross-run comparison requires complete matching cases, source/declaration,
activated-weight and global-input hashes. Report case-wise compute speedup.
Neither a speedup nor Slurm COMPLETED authorizes training. These resident
synthetic timings exclude real loaders, trim/stream behavior, validation,
restart/replay, storage and full-schedule margins. They cannot produce a
production walltime recommendation. They may identify same-computation
optimization targets or justify considering a separately labelled two-node
variant. Distributed normalization, per-rank RNG/streams/trimming and recovery
still need explicit implementation and complete variant-specific admission.
Any later production must retain the user's full recommended walltime in one
allocation and fit the reviewed limits; no shortened or segmented fallback is
enabled here. No extra full reference training follows automatically.

## User submission

**Interpreter preflight correction (2026-12-16):** the first submission attempt
stopped at `Existing recorded interpreter required`, before any scheduler call
or submission intent. The original campaign launcher records a resolved path;
the diagnostic incorrectly compared that string literally with `bin/python`.
It now compares both resolved executable paths, as the existing worker does.
An alias and its canonical name (for example `bin/python3.10`) are accepted only
when they resolve to the same executable. A different executable still fails,
and the archived runtime-environment equality check remains mandatory. Commands,
PATH/library setup and frozen metadata retain the recorded interpreter spelling.
No environment or archived file is changed. Preserve the failed `v1` directory
and use fresh diagnostic output `v2` below; no job cancellation is needed for
that preflight failure. Unknown/partial submissions still cannot be retried
blindly.

Commit/push the three new diagnostic scripts, their tests and this documentation,
then pull on Tigris. Use the existing interpreter; do not install anything.
Preview performs metadata/source reads only. `--submit` freezes a fresh output,
checks actual environment and storage, reads partition/queue information and
runs `sbatch --test-only` for **both resource requests before submitting either**.
Account, inherited QoS and initial request feasibility are checked by Slurm;
compiled NCCL is not evidence that cross-node communication works. That is
checked in the allocated two-node job. Neither preflight is benchmark-derived
production feasibility.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull
PY=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python
CAMPAIGN=checkpoints/part_ev_relational_template/relational_template_s101_logpathfix1
DIAG=diagnostics/relational_gh200_scaling_1431309_v2

"$PY" -B scripts/submit_part_ev_relational_gh_scaling_diagnostic.py \
  --campaign "$CAMPAIGN" --output "$DIAG"
"$PY" -B scripts/submit_part_ev_relational_gh_scaling_diagnostic.py \
  --campaign "$CAMPAIGN" --output "$DIAG" --submit

squeue --me -o '%.18i %.38j %.12T %.12l %R'
```

Successful output: `world_1_summary.json`, `world_2_summary.json` and three
`world_<world>_rank_<rank>.json` files inside `$DIAG`. Paste both summaries;
operator summaries in the rank files support the next bottleneck diagnosis.
Every result states `authorizes_training=false`. There is no production
dispatcher, completion/evaluation chain or automatic admission in this tool.

Submission intentions are durably recorded before each `sbatch`. An unknown
acknowledgement, failed second submission or existing diagnostic directory
blocks blind retry. Inspect the saved intentions, acknowledgements, logs and
owned accounting before deciding recovery; this helper never cancels or
resubmits a partial chain automatically.

## Local verification

Initial focused run: **34 passed, one skipped** in 10.76 seconds, using the
existing local Python 3.10/Torch CPU environment. The skip is the real
two-process Gloo test: this wheel advertises Gloo but its device constructor
reports `makeDeviceForHostname(): unsupported gloo device`. This is not a
successful distributed test. The enabled single-process CPU scaler test
independently verifies a successful Ranger update followed by overflow with
exact model/complete-optimizer preservation. No dependency was installed.

Local checks cover archived identity/tamper rejection, no-write preview, the
one-/two-node requests, LF shell syntax, frozen dependency imports, preflight
ordering, unknown/partial submissions, CPU full-model activation/gradients,
Ranger failure handling, profiler serialization and incomplete timing rejection.
Actual GH200 AMP, full-capacity memory, SyncBN, NCCL/interconnect performance and
two-node scaling remain unmeasured locally. Local software checks cannot pass
remote diagnostic stages or production admission.

Interim local failures were corrected before this final run: a Windows path
assertion used POSIX separators, and the tiny overflow fixture originally
formed a squared FP16 loss whose scaled derivative overflowed. That fixture
now uses FP32 cross-entropy, as the full diagnostic does. No production loss,
scaler policy, precision scope or tolerance was changed to obtain a pass.

After the interpreter preflight correction, the full focused suite reports
**38 passed, one skipped** in 23.29 seconds; `git diff --check` is clean. Added
metadata/scheduler-fixture regressions accept the resolved alias, preserve
recorded worker argv and archive hashes, and reject a different executable or
changed runtime environment before any submission. The same unusable local
Gloo transport remains the only skip. Actual Tigris preflight and hardware
execution remain pending; no remote command, job or environment was changed.

## Supplied results and next trial

The user subsequently supplied summaries/rank extracts for jobs **1431666** and
**1431667**: both complete, with non-admitting flags, matching source/declaration,
input and activated-weight hashes. All 309 active-tensor gradient, applicable
SyncBN and joint-overflow checks passed. Timed/profiled skips were zero; some
warmup skips occurred. Worst reserved memory was 39.14 GiB single-GPU and
19.67 GiB per distributed rank. Case-wise speedups were 1.290 ordinary, 1.222
mixed multiplicity, 1.207 seam/tails, 1.232 slack extreme and 1.237 near symmetric.
The worst two-node time was **1.6188584 seconds/attempt**. This remains above the
earlier conditional budget target; it is not a new full-schedule projection.

The native range nearly halves, while solver ranges do not shrink; each rank
still launches about 36,000 kernels per profiled attempt. CPU dispatch/autograd
and launch overhead are plausible targets, alongside observed communication
waiting. Inclusive annotation ranges overlap and are not exclusive kernel costs.
The approved next step is an isolated [solver execution trial](GH200_SOLVER_EFFICIENCY_DIAGNOSTIC.md).
Its software prepares a paired one-GH200 compile/eager diagnostic; production
packages, existing source snapshots and campaigns are unchanged. Hardware
qualification and speedup remain pending, with no automatic production adoption.
