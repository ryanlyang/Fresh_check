# Approved Tigris-only stem precision exception

The user explicitly approved implementing/testing this versioned exception on
2026-12-15, after the four-way actual-GH200 diagnostic. It is a precision variant
of the particle-field architecture, not an unchanged original-precision run.
No classification accuracy/rejection improvement has been measured.

Original native AMP failed two of 32 development jets. Classifier-only FP32
retained those failures. Stem-only FP32 met all recorded forward/CE comparisons
(worst FP32 ratio 0.89970198); stem plus classifier also met them. Native repeats
were exact and strict FP32/FP64 comparisons passed. These are development
observations, not production admission or a guarantee on new numerical fixtures.

## Exact approved profile

`particle_field_tigris_stem_fp32_v1` disables autocast around **only `embed1`
and `embed2`**. Their intervening exact GELU consequently executes in FP32.
All other 75 scalar linear maps, including both classifier maps, retain the
original FP16 training autocast. Field/geometry/normalization reductions and
FP32 evaluation remain unchanged. FP32 master weights, private seed-101
initialization, parameter order/names/counts and all buffer bytes are preserved.
Full FP64 mathematical-test mode remains FP64. The implementation uses
persistent linear classes, not temporary diagnostic overrides or detached paths.

The independent `part_ev_particle_field_stem` namespace has its own source,
schema, task, output directory, worker, job names and stop markers. Original
Tigris and SPORC factories/defaults and all frozen campaigns remain unchanged.
No checkpoint transfer or migration from them is authorized. Shared field,
geometry, normalization, oracle and observation code is imported explicitly
from the original package; the protocol/runtime templates retain their checks.

## Admission boundaries

The original per-jet forward rule is unchanged:
`L2(error) <= .002 + .002*L2(reference)`. Strict FP32/FP64, CE, per-parameter
gradient-v2, active routes, checkpoint/input gradients, native scaler/learning,
restart, stream, memory, storage and runtime bounds retain their meanings.
Actual named GEMM operand/output and GELU evidence must authenticate exactly
the two FP32 maps and the other 75 FP16 maps; output casts cannot substitute
for FP32 GEMMs. Summary and initially queued dispatch independently reconstruct
raw proof and source/job/environment/GPU identity. Missing/failed gates block
automatic production. No diagnostic report is admission evidence.

The original cotangent/CE derivative cases `(3,618)` and `(7,1770)` remain
required, with complete AMP/FP32/independent-FP64 banks for all 227 parameters.
Prospective forward qualification freezes **new input seeds 5039 and 8713**,
lengths 1,2,3,7,17,65,97,128, two jets per case, and model seed 101. This
declaration was written before evaluating their new-profile outputs. Each jet
must meet the original rule; small lengths 1,2,3,7 also require the independent
FP64 oracle. A failure stays recorded and blocks admission without retuning.

Packets/specs bind the complete approved training-precision manifest. New
packet schemas and scientific/source/campaign identities reject original or
SPORC proofs and falsely relabelled profiles. No new full control is authorized.
Input information, data/preprocessing/streams, Ranger/LR, global batch 512,
1,000,000 attempted updates, all 50 validation checks, CE-only optimization,
checkpoint selection, continuation/storage limits and evaluation policy stay
fixed. No independent test data is opened. Any future result must disclose this
precision exception rather than attribute a difference solely to architecture.
