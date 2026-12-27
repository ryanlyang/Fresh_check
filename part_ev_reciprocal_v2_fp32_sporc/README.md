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
threads, 135-minute benchmark**, with the existing 900-second reserve. Both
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

Commit/push locally, then pull on SPORC before using this fresh output:

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
RECIP_FP32="$PWD/checkpoints/part_ev_reciprocal_v2_fp32_sporc/reciprocal_v2_fp32_s101_v2"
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
Use the fresh **v2** path above after pushing locally and pulling on SPORC.
Actual CUDA/NCCL qualification still requires this complete fresh benchmark.

Retry validation on local Python 3.14 / CPU PyTorch 2.12.1: 215 tests passed,
one CUDA-only test skipped; four focused follow-up checks passed for exception
phase restoration and owner lookup errors after the native memory snapshot.
The suite includes both-rank profile rejection, full numerical/precision
proofs, populated disk state, overflow/restart/engine recovery, cold committed
source imports, the unchanged diagnostic and host-memory admission. Changed
Python sources also pass Python 3.10 grammar checking. Local CPU execution
does not establish CUDA/NCCL or SPORC PyTorch 2.5.1 runtime qualification.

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
