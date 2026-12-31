# Fresh two-A100 reciprocal v2 FP32-core benchmark

User-authorized on December 27, 2026 after diagnostic **22266276** passed
independent review. [Adoption and scope](../part_ev_reciprocal_v2_fp32_source/ADOPTION_20261227.md)
record the exact evidence, request hash and numerical policy.

This is a separate source/schema/task/science identity. Fresh candidate
construction, all source proofs, distributed timing and restart use the
reviewed FP32 pure macros with AMP elsewhere. The eta=.0625 initializer,
1,238,324 parameters / 147 tensors, two early State-EV blocks, three independent
two-step macros, two class blocks and ten SyncBN populations are unchanged.
The native control remains disposable timing evidence.

All original numerical bounds, 215 active gradient units, fixed256 qualification,
geometry coordinate/mass policies and full benchmark checks remain. Both ranks
also require fresh full 80-case core banks at both powers 0 and -20, with raw
source/job/rank bindings and independent CPU FP32/FP64 scalar reconstruction.
Precision checks require the actual FP32 scope during forward and checkpoint
recomputation and native AMP outside the core. Complete state additionally
binds this precision identity, guarding the live macro classes and checkpoint
settings. The strengthened v2 real-ROOT boundary retains three successful
updates and two independent full restorations.

Request: one tier3 node, **two A100s, eight CPUs, 128 GiB host memory, two Torch
threads, 240-minute benchmark**, with the existing 900-second reserve. Both
4,200-attempt real-stream arms, N128 stress/pathologies, learning/restart/overflow,
normalization, actual ROOT replay/validation, profile/latency/inference,
checkpoint I/O, finite-file/global metrics, owner/account/QoS/environment
authentication, 90% memory gates and 1.30 runtime margin remain. The 16-GiB
combined proof / two-GiB source-proof ceilings, source cap and four-GiB free
reserve remain. Old diagnostic tensors, data and checkpoints are not copied.

Public modes queue only **prepare -> benchmark -> summary**. Production,
dispatch, resume and evaluation entry points are excluded from this request.
A failed production budget remains a rejection under the existing live limit;
no clamping, automatic splitting or walltime change is introduced.

After v4 benchmark **22273044** passed independent review, the user authorized
a **four-day eighteen-hour initial production allocation and manual continuation after
January 5 maintenance**. Use the [separately frozen allocation controller](../part_ev_reciprocal_v2_fp32_sporc_allocation/README.md),
which retains the admitted v4 snapshot and full 13,240-minute recommendation.
The public benchmark-only route remains unchanged.

That initial train **22276766** never started: Slurm removed it at its prior
latest-start cutoff. The user then explicitly set the deadline to **actual
maintenance start, January 5 at 08:00 Eastern**, and authorized a **five-day first-start
retry**. Use the [separate retry controller](../part_ev_reciprocal_v2_fp32_sporc_retry5d/README.md),
which preserves the old controller and jobs, authenticates zero prior progress,
and reuses the same admitted v4 candidate without another benchmark.

The five-day retry queued train **22277046** with downstream jobs
22277047/22277048/22277049. While that chain remained pending, the user
authorized cancelling it and replacing it with **four days eight hours**, still
ending by actual maintenance start. Use the [guarded replacement controller](../part_ev_reciprocal_v2_fp32_sporc_retry4d8/README.md)
with `--mode replace --reviewed`; it verifies pending/never-started state before
holding/cancelling the exact chain, confirms cancellation, and preserves every
old source/journal rather than resetting or duplicating the experiment.

Commit/push locally, then pull on SPORC before using this fresh output:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
RECIP_FP32="$PWD/checkpoints/part_ev_reciprocal_v2_fp32_sporc/reciprocal_v2_fp32_s101_v4"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc.sh \
  --mode plan --output "$RECIP_FP32"
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc.sh \
  --mode benchmark --reviewed --output "$RECIP_FP32"
```

Read status and independently review finished raw evidence:

```bash
bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc.sh --mode status --output "$RECIP_FP32"
CUDA_VISIBLE_DEVICES="" bash sbatch/submit_part_ev_reciprocal_v2_fp32_sporc.sh \
  --mode review --output "$RECIP_FP32"
```

Acknowledged submissions are idempotent. Unknown acknowledgements and partial
chains retain durable intent and block blind retries; inspect the existing
owned-job reconcile/repair paths. No jobs are submitted by local testing.

## Profiling retry after job 22267106

The user-provided v1 output records incomplete benchmark **22267106**, stopped
at `profile` after the independent, gradients, normalization, failures,
learning, restart, stream replay and actual-model continuation stages. No
timing arm finished. Its generic error did not retain the missing label names.
Rank zero also reported `ProcessLookupError` reading an exited child in `/proc`.
Summary **22267107** correctly rejected the incomplete benchmark. The old
snapshot and failure remain unchanged; no production is admitted.

The fresh source uses a parameter-free subclass of the reviewed FP32 macro.
It detects actual autograd execution at Python entry and sets/restores the
native phase across the entire pure call, so the original
`refinement.recompute` annotation also opens when a CUDA worker does not
inherit ContextVars. This is the locally reproduced explanation for the
missing scope; the failed GPU job did not identify its exact missing set.
The force, FP32 autocast scope, checkpoint settings and all numerical bounds
are unchanged. Local regression reproduces the old missing label using an
empty context during real checkpoint backward and checks exact output,
all parameter/input gradients, RNG and phase restoration against the reviewed
class. Actual two-rank CPU profiling retains all thirteen required scopes.

Both process-accounting layers now tolerate only `ProcessLookupError` for a
discovered child or non-owner task. Completed reads and cgroup peaks/events
remain; owner/cgroup `ProcessLookupError` and unrelated I/O errors still fail.
Prior sampled peaks, thread-created children, OOM rejection and the 90% host
limit are tested. This change adds no persistent payloads or dataset copies.

For this route the identical mandatory profile now runs **first**, before the
lengthy numerical bank. Both ranks' required, observed and missing scope sets
are retained in `benchmark.json` on a scope rejection, including a failure on
only one rank. The check is not duplicated and no later gate is skipped.
That correction used a fresh **v2** snapshot. The current retry uses **v4**.
Actual CUDA/NCCL qualification still requires this complete fresh benchmark.

Retry validation on local Python 3.14 / CPU PyTorch 2.12.1: 215 tests passed,
one CUDA-only test skipped; four focused follow-up checks passed for exception
phase restoration and owner lookup errors after the native memory snapshot.
The suite includes both-rank profile rejection, full numerical/precision
proofs, populated disk state, overflow/restart/engine recovery, cold committed
source imports, the unchanged diagnostic and host-memory admission. Changed
Python sources also pass Python 3.10 grammar checking. Local CPU execution
does not establish CUDA/NCCL or SPORC PyTorch 2.5.1 runtime qualification.

## Per-forward inference audit after job 22268459

The supplied v2 output records both actual A100 profile rows passing, with no
missing scopes. All ten prerequisite checks completed. Candidate logs show all
4,200 measured training attempts and all forty attempts in each stress,
near-collinear and mixed-multiplicity window. The run then stopped inside
root-only inference with `All six FP32 macro contractions required:
forward/projection`. The arm had not returned, so `models` remained empty and
summary 22268460 rejected incomplete benchmark 22268459.

The inference audit surrounds twenty throughput forwards (and subsequently
100 latency or three full-validation forwards), while the adopted precision
validator expected six contractions for the entire context. Six is the correct
count for one forward. A local two-forward reproduction produced twelve in
each learned scope and failed the old rule.

Fresh source records an ordered, bounded ledger for every model forward,
including its actual module observations and functional operation counts.
Every individual candidate forward still requires exactly six FP32 contractions
in each of the four learned scopes and FP32 statistics/updates. The ledger's
forward macro operations must equal the aggregate observed operations. A missing
call, wrong dtype, wrong population, or compensating five/seven-call pair fails.
Training still requires one forward and the original six recomputed contractions
per scope. Outside-core activations, masters, buckets and backend flags retain
their checks. Readers default to one forward; larger windows must declare their
expected population explicitly. The inference admission reader requires precisely
twenty, 100 and three observed forwards for the existing windows. Control forwards retain their
full module observations as well. The original diagnostic validator is unchanged.

The first mandatory profile now also runs two actual FP32 no-grad forwards on
rank zero through the same root helper-thread path. Both ranks retain identical
precheck evidence and admission revalidates it. Scope agreement is coordinated
before this root collective, including when only one rank lacks a scope. A
precheck failure stops before the independent numerical bank. This tiny N17
check does not replace full inference timing or any other benchmark gate.

The original three inference populations, warmups, iteration counts, timing
boundaries, ROOT streams, training schedule and all numerical bounds remain.
The ledger retains counts/dtypes/module names only, with at most 100 forward
records per audit and no tensor copies. Failed v1/v2 snapshots remain failed.
That inference correction used a fresh **v3** snapshot. The storage-accounting
correction below uses **v4**. The existing benchmark/source budget and four-GiB
free-space reserve still apply.

Local validation: 153 regression tests passed, with one CUDA allocator test
skipped; forty focused per-forward/reader/DDP precision checks and five window/
batch-one/N128 shape checks passed. These include real CPU two-rank root-helper
failure handling, all three inference iteration counts on both arms, exact
outputs/state/RNG preservation, forged-ledger rejection, single-forward training
and recomputation, numerical proofs, cold frozen-source execution and four-port
distributed gradient/learning/overflow/restart/engine recovery. Compact CPU
fixtures do not measure full 256/512-event A100 throughput or establish CUDA/NCCL
qualification. Python 3.10 grammar is checked; actual SPORC PyTorch 2.5.1 and
full inference timing still require the fresh benchmark.

## Benchmark-only storage after job 22270092

The supplied v3 output records passing profile rows and the two-forward root
inference precheck. All prerequisite stages completed, followed by all 4,200
candidate training attempts. The run stopped at the checkpoint I/O probe before
candidate validation and the control arm: the guard requested 17.739 GiB while
17.352 GiB was available. No timing arm was committed and the summary correctly
rejected incomplete benchmark 22270092.

The disposable probe called `check_storage(..., production=True)`, even though
this public route schedules only prepare/benchmark/summary. This reserved an
additional 0.7575209439 GiB for future production outputs. With the declared
benchmark-only mode, the requirement at that point would have been approximately
16.981 GiB using the displayed rounded figures. The probe now lets the storage
guard select the recorded launch mode. Automatic production pipelines retain
their full reservation through `auto_production`; actual production publishing
continues to request production storage explicitly. The sixteen-GiB proof cap,
256-MiB source cap, authenticated written-file credit, per-write reserve and
four-GiB safety reserve are unchanged.

The worker also rechecks exact remaining headroom at `storage_preflight` before
profiling and the long independent bank. This detects space consumed while a
job waits in the queue. It writes the ordinary failure artifact if the guard
rejects and does not delete files or waive the check.

V3 used 75m44s before candidate validation and the complete control arm. V4
prospectively requests **four hours**, including the unchanged fifteen-minute
shutdown reserve: 225 useful minutes. Both full 4,200-attempt arms, all other
probes, training recipe and numerical gates remain. The old 135-minute request
and failed source snapshots remain historical evidence; no interrupted timing
arm is adopted or spliced into v4.

Push locally and pull on SPORC before using the fresh **v4** command above. A
fresh benchmark initially requires 20.250 GiB headroom including reserve.
Previous size measurements put the v1/v2 failed probes near 6.2 GiB together;
that is an inventory lead, not deletion authority. Retain v3, all diagnostics
and all production/restart/selected payloads while any narrower cleanup is
reviewed. No quota or proof budget is reduced to make the retry fit.

Local storage regression: 23 checks passed, including the displayed quota
counterexample, all five original/current port reservation modes, rejection at
one byte below the requirement, proof-cap rejection, three genuine complete
CPU Ranger/model/scaler/RNG/private-stream write/load roundtrips, retained
automatic-production rejection, startup rejection before costly probes, actual
two-rank profile/precheck coordination and cold frozen-source execution. The
four-hour scheduler request and Python/Bash entry points were checked. Actual
SPORC execution, current exact free space and any cleanup remain remote checks.

## Local validation

Forty new route checks passed on local CPU PyTorch. They include exact v2
initialization/object/RNG preservation, FP32/FP64 full equations and gradients,
real CPU FP16-emulated outside-core AMP and FP32 forward/recomputed scopes,
all 160 raw core packets and independent scalar references, all three full-model
gradient cases, all 16 forward cases, exact fixed256 unscaling, checkpoint/eager
proofs, precision/inventory/forged-evidence rejection, populated disk restore,
all 13 profile scopes, actual two-process Gloo normalization/147 gradients/
learning/seven continuation trials including overflow, both v2 ROOT boundary
restorations with explicitly synthetic loaders, transactions/fake scheduler,
isolated committed-source import/core execution and tampering checks.

Twenty-seven original-v2/geometry/port regression checks also passed; one
existing OS-dependent interpreter-symlink check was skipped on Windows.
Python 3.10 grammar and Bash syntax were checked. Actual CUDA/FP16/NCCL,
official ROOT loading, full timing/memory and scheduler admission remain for
the fresh two-A100 benchmark; the preceding single-A100 diagnostic is not a
replacement for those checks.
