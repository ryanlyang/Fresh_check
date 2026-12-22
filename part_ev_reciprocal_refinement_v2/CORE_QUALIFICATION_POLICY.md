# Adopted reciprocal v2 core qualification

The user explicitly adopted this correction on 2026-12-21 after A100 diagnostic
job 22243459. Policy identity:
`reciprocal_v2_core_autocast_scope_and_fixed_downscale_v1`.
It replaces the unscaled core probe's execution policy **for new reciprocal v2
qualification only**. It changes no model equation, initialization, trainable
parameter, learned forward precision, production GradScaler, objective or Ranger
recipe. This adoption authorizes no job submission or production admission.

## Evidence and reason

The user-supplied actual A100 report for
`reciprocal_v2_eta00625_20261221_v3` completed collection. All 80 prospective
corrected core cases passed, along with full-model gradient and forward banks,
structural checks, initialization, independent mathematics, checkpoint
recomputation and short synthetic learning. The original core bank still failed
30/80. Its original `diagnostic_passed=false` and `authorizes_training=false`
remain historical facts; no report or frozen source is rewritten.

Local decomposition found two distinct verification issues. The scalar oracle's
internal differentiation inherited autocast, permitting FP32 normalization
operations to be re-autocast in backward. Separately, stress operands near zero
produce very large legitimate derivatives: one zero-state FP32 state-gradient
maximum is about 3.81e8, outside FP16 range during an unscaled learned backward
matrix product. Correcting the oracle scope alone left 28 nonfinite local cases;
the fixed downscale also resolved those in CPU emulation. The subsequent A100
corrected bank passed 80/80. Matching old failure counts alone do not prove that
all individual remote failures had identical causes.

The fixed scale is part of the qualification program. In finite precision it can
change rounding and underflow, so every complete gradient is compared **after
unscaling**, in its original units; finiteness of the scaled loss alone is never
sufficient. These results do not establish classification gains, long-run health
or two-GPU feasibility. The remote raw packets from job 22243459 have not been
retrieved and independently authenticated in this checkout.

## Exact scope

- Retain all 80 original cases, in original order: seeds 2409 and 4291; lengths
  1, 2, 3, 7, 17, 65, 97, 128; state scales 0, .001, .01, 1, 1000. Retain the
  original Gaussian operands, masks and explicit time scalars, including `t_raw=0`.
  The approved model's initial eta=.0625 does not replace these stress operands.
- Retain the scalar potentials, two-step analytic and independent scalar programs,
  and learned forward contractions under their original AMP policy. Run the
  scalar oracle's internal `autograd.grad(..., create_graph=True)` outside
  autocast. Run the outer backward outside autocast as well.
- Multiply the disposable outer scalar objective by fixed `2^-20`. Retain all
  seven FP32 scaled and unscaled gradient arrays: state, anchor, bias, P, T,
  t_raw and q_raw. Require complete shapes, finite values and exact division by
  the declared scale. There is no adaptive scaling, retry, optimizer or extra loss.
- Retain the original analytic AMP versus FP32 force bound, per-jet L2:
  `.002 + .002 * norm(reference)`. Retain analytic versus scalar AMP force,
  output and each complete outer-gradient bound, whole-tensor L2:
  `.001 + .01 * norm(reference)`. No fixtures or tolerances are removed.
- Authenticate each raw packet's bytes/hash and case identity; enforce complete
  ordered case/role/leaf inventories. Independently regenerate the scalar AMP
  program on CPU from the original deterministic operands and reapply the
  original reference bounds. Saved green flags cannot satisfy this check.
  Actual-GPU consumers must require CUDA evidence and separately authenticate
  source, job, environment and hardware at their enclosing admission boundary.

## Metadata, reporting and remaining work

New diagnostic request/report schemas end in `_v2`; requests, reports and the
combined science/protocol hash bind the full adopted policy. New
`checks.core_force_outer_bank` records must use this policy and pass independent
raw reconstruction. New diagnostics continue collecting the original unscaled
bank under `investigations.legacy_unscaled_core_force_outer_bank`, preserving
its actual failures without counting that superseded execution policy as a
second required core gate. Every other required check remains required.

Old prospective packets retain their original policy identity and are not
accepted as newly collected adopted-policy evidence. Old snapshots continue to
use their own frozen code and schemas. There is no command to flip an existing
report's flags. A new CPU diagnostic can report numerical checks passed while
remaining explicitly CPU emulation and `authorizes_training=false`.

A separate [v2 two-A100 benchmark and production port](../part_ev_reciprocal_refinement_v2_sporc/README.md)
now implements this reconstruction independently in summary and dispatch,
alongside every existing correctness, gradient, numerical-health, full-capacity
memory, distributed restart and measured-runtime gate. Actual remote admission
is still pending. The standalone diagnostic never submits production. The existing v1 SPORC/Tigris
ports, campaigns, queue requests, continuation/storage policies and full-training
completion/evaluation requirements remain unchanged.
