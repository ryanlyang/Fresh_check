# Proposed Tigris stem-and-classifier precision exception

**Status: implementation/testing approved by the user on 2026-12-15.** The
additional scope is implemented in the independent
[stem-and-classifier family](../part_ev_particle_field_stem_classifier/README.md).
Its [approved profile](../part_ev_particle_field_stem_classifier/PRECISION_EXCEPTION.md)
and local verification record govern that variant. Actual GH200 production
admission remains pending. The original stem-only approval is unchanged.

## Reason and evidence

The [identical-input GH200 replay](GH200_SAVED_INPUT_REPLAY.md), job 1431329,
reproduced the failed stem outputs exactly. Stem-only FP32 retains one failing
jet; classifier-only retains two. The combined intervention meets all recorded
forward and CE comparisons on the same development inputs: 32 jets against
FP32 and 16 against independent FP64, worst FP32 error/limit 0.877495446161302.
This supports testing a combined profile. It does not establish prospective
generalization, gradient health, training feasibility or a classification win.

## Exact requested scope

Approved version: `particle_field_tigris_stem_classifier_fp32_v1`, one Tigris
GH200 only. During training, use persistent autocast-disabled implementations
for exactly **embed1, embed2, classifier1 and classifier2**. The exact GELU after
embed1 and the exact GELU after classifier1 consequently execute in FP32.
Preserve full FP64 mathematical-test mode rather than force FP64 inputs to FP32.

The other **73 learned scalar linear maps** retain original FP16 autocast.
Field/geometry/normalization reductions retain their declared precision. Final
training logits are the raw FP32 classifier outputs, without a compensating
FP16 cast, centering, rescaling or changed comparison units. CE already uses
FP32 and remains the only objective. Evaluation stays FP32.

Architecture, dimensions, parameter names/order/counts, initial tensor/buffer
bytes and private seed-101 initialization remain unchanged: 2,458,763 parameters
and 227 parameter tensors. Implement and verify this as a separate precision
variant with independent source/schema/task/output/proof identities. Preserve
original Tigris/SPORC factories, the approved stem family and every frozen
campaign. No checkpoint migration or benchmark warm start is part of the scope.

## Qualification and comparison boundaries

Keep the original numerical bounds, native backend settings, raw-proof
reconstruction and all existing substantive checks. Observe actual named GEMM
operands/outputs and exact GELUs for precisely this profile, including backward
and checkpointed execution where required. Match proofs and checkpoints to its
complete versioned precision manifest; old or relabelled evidence cannot admit
the candidate.

Before computing any new-profile outputs on them, freeze new untouched
prospective numerical seeds with the same lengths 1,2,3,7,17,65,97,128, two jets
per case and small-length independent FP64 coverage. Seeds 618/1770 and now
5039/8713 are development/regression evidence; passing them cannot replace this
fresh qualification. Preserve the required complete original cotangent/CE
gradient banks and all active-route, learning, scaler, restart, continuation,
transaction and completion/evaluation checks. A fresh failure remains blocking;
do not repeatedly change seeds or bounds to obtain admission.

Keep fresh seed 101, the same data/information/preprocessing/streams, Ranger/LR,
global batch 512, 1M attempted updates, 50 committed checks, CE-only training and
checkpoint/evaluation rules. No new full control training or test access is
requested. Obtain fresh actual-GH200 correctness, numerical-health, capacity and
measured-runtime evidence. Request the full recommended production walltime in
one allocation within the existing limits; infeasibility blocks production,
without shortening work, raising caps or silently adding segments.

After approval and local software verification, retain the initial
prepare -> benchmark -> summary/admission -> dependent dispatch workflow.
Summary and the already-queued dispatcher independently reconstruct admission
before exactly one candidate production chain; then completion gate -> evaluation
-> reporting. Queueing/submission is a later explicit action, not authorized by
this proposal. Any resulting comparison must disclose the additional precision
exception; it cannot isolate an architectural effect from precision alone.
