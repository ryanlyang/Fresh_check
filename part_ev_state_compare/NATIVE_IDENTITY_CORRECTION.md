# Scoped native-path BatchNorm identity correction

Applies only to the disposable **selective depth routing** and **multiple learned
modes** initial native-path comparisons on SPORC. It changes no architecture,
training arithmetic, weights, recipe, parameter count, optimizer, checkpoint or
restart implementation. Other studies and frozen campaigns are unchanged.

## Evidence and decision

Depth benchmark `22190079` failed at exact post-forward native/candidate state
comparison, on `pair_embed.reference.embed.prefix.5.running_mean`. Its preceding
FP32 logits, original-gradient and RNG checks passed. This was not an OOM.

Diagnostic `22192001` collected evidence on both A100 ranks. Low-instrumentation
FP32 native/native, native/routing and native/fresh-native probes showed maximum
BatchNorm running-stat differences of `1.862645149230957e-9`. AMP probes and traced
comparisons were exact; parameters/optimizer were unchanged, immediate restores
and RNG were exact, and logits/gradients stayed inside the frozen bounds. The
diagnostic does not reconstruct every earlier kernel/allocator history, quantify
the original failed tensor's error, or authorize production.

The narrowly approved correction is to treat **post-forward FP32 BatchNorm
running means/variances** as floating numerical results, not serialized-state
restoration. Reuse the existing FP32 forward tolerance; do not widen it.

## Versioned numerical contract

Admission policy: `post_forward_batchnorm_fp32_v1`.

| Check | Requirement |
| --- | --- |
| Shared parameters and all buffers at construction | Exact, including BN running statistics |
| Shared state immediately after the probe's state copy | Exact, including BN running statistics |
| Post-forward parameters, other floating buffers, integer counters | Exact |
| Post-forward registered BN `running_mean` and `running_var` | FP32; `abs(candidate-native) <= 1e-6 + 1e-5*abs(native)` |
| Those same statistics in the AMP identity probe | The **same FP32 bounds**, not AMP activation bounds |
| RNG and trimmer state, counters, call coverage | Existing exact requirements unchanged |
| Features/logits and original gradients | Existing precision-specific bounds unchanged |
| Immediate checkpoint restoration and rolling restart probes | Existing exact restoration / frozen trajectory bounds unchanged |

Both compared states must be finite and have matching keys, shapes, dtypes and
devices. The exception is discovered from actual registered BatchNorm/SyncBN
module ownership, not `running_mean`/`running_var` suffix matching. BatchNorm
affine parameters and `num_batches_tracked` are never exceptions. A similarly
named non-BatchNorm buffer is never an exception.

Preparation records a canonical typed inventory of the shared state and eligible
BN buffers. CPU BatchNorm and worker SyncBatchNorm yield the same inventory.
The worker verifies the native/candidate inventories agree. Each FP32/AMP probe
records separate exact initialization/copy proofs, exact other-state key coverage,
and every eligible statistic's maximum absolute error and maximum elementwise
tolerance ratio. Admission independently checks these against the prepared
inventory and fixed policy. There is no blanket `base_state_exact` claim about
post-forward statistics and no silent repair/reload of differing tensors.

The admission policy participates in each campaign's science hash. The native
control's scoped training/runtime identity and all numerical `PARITY` constants
remain unchanged; the new helper is benchmark-only.

## Recovery and queue boundary

Commit/push these changes and pull them on SPORC. Use each launcher's existing
`plan` followed by `benchmark` or reviewed `pipeline`, with a **new output path**.
Full paired two-A100 benchmark admission must pass before automatic production
dispatch. The short identity diagnostic cannot substitute for that benchmark.

Previously frozen snapshots retain the old exact check. Pulling this fix does
not alter the failed depth campaign, the already queued modes benchmark, or any
running job. Review/cancel obsolete jobs separately before replacement if desired;
this correction itself does not submit, cancel, mutate or reinterpret them.

Local regression coverage includes real native/candidate identity probes with
injected tiny BN drift, excessive drift, parameter/counter/RNG changes and altered
initial BN state; typed-buffer/shape/dtype/nonfinite checks; AMP-bound evidence
tampering; and the existing launcher, restart, control and admission suites.
Actual CUDA/SyncBN/ROOT validation remains the queued benchmark's responsibility.
