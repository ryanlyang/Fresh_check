# Frozen prospective numerical population

Declared 2026-12-15 before evaluating any outputs for this population with
`particle_field_tigris_stem_classifier_fp32_v1`. Input seeds are **12409 and
19081**, in that order, at lengths **1,2,3,7,17,65,97,128**, two jets per case,
model seed **101**. This is sixteen cases / 32 jets. Lengths 1,2,3,7 additionally
require the independent FP64 oracle (sixteen jets). The order is length first,
then seed. Preserve original fixture generation and all numerical constants.

All jets must meet the unchanged raw per-jet criterion:
`L2(error) <= .002 + .002*L2(reference)`. CE and strict FP32/FP64 comparisons
remain separately required. AMP classifier logits are raw FP32, with no cast,
centering, rescaling or averaging to change the units. The other 73 learned
scalar maps retain FP16 autocast, so this is still mixed-precision execution.

Input seeds 618/1770 and 5039/8713 are now development evidence, including
GH200 replay 1431329. They cannot replace this qualification. Original
cotangent/CE gradient cases (3,618) and (7,1770) remain required regressions.
No new seed is chosen in response to outputs; any failure stays recorded and
blocks admission. This declaration is included in frozen source closure and the
full versioned profile is bound into launch, raw proofs and checkpoints.

CPU emulation is local evidence only. Actual GH200 qualification and all later
correctness, gradient, learning, restart, capacity and measured-runtime gates
remain required. No classification score, test-set outcome or training result
was used to choose this population.
