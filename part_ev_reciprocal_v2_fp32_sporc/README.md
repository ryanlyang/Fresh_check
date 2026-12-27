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
RECIP_FP32="$PWD/checkpoints/part_ev_reciprocal_v2_fp32_sporc/reciprocal_v2_fp32_s101_v1"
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
