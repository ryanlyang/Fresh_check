# Approved Tigris stem-and-classifier precision exception

The user explicitly approved implementing/testing this versioned exception on
2026-12-15 after the identical-input GH200 replay 1431329. The earlier stem-only
family and its failed qualification remain separate and unchanged.

## Exact approved scope

`particle_field_tigris_stem_classifier_fp32_v1` disables training autocast around
exactly `embed1`, `embed2`, `classifier1` and `classifier2`. The exact GELUs after
embed1 and classifier1 consequently run in FP32. The other 73 learned scalar
maps keep original FP16 autocast; field/geometry/normalization reductions retain
their declared precision. Final training logits remain raw FP32, without an
FP16 cast or changed error units. CE-only training and FP32 evaluation remain
unchanged. Full FP64 mathematical-test mode is preserved.

Persistent linear classes reuse original parameter/buffer objects and seed-101
initializer bytes: 2,458,763 parameters, 227 parameter tensors. There are no
extra initialization draws, detached gradients or architecture changes. The
independent namespace/schema/task/output/worker/proof identities are
`part_ev_particle_field_stem_classifier`; original Tigris/SPORC and stem-only
factories and every frozen campaign stay intact. No checkpoint migration or
benchmark warm start is authorized.

## Evidence and qualification

User-pasted diagnostic 1431329 metadata reports exact archived stem reproduction
and persistent/temporary equivalence. Stem-only retains one failing jet;
classifier-only retains two. Stem plus classifier meets all recorded forward
comparisons (32 jets vs FP32, 16 vs independent FP64), worst FP32 ratio
0.877495446161302; every CE comparison passes. Reported report SHA256 is
`957dab8ce5659f9b37f1527c94d4bb7bc3d8214c7eb2cf0be27e23add739d599`.
This is development evidence, not fresh qualification, training feasibility or
a JetClass accuracy/rejection result. Remote raw reports were not reopened here.

The [new prospective population](PROSPECTIVE_NUMERICAL_POPULATION.md) freezes
seeds 12409/19081 before their outputs are computed, at the same eight lengths,
two jets per case, with small-length independent FP64. Retain original
cotangent/CE gradient cases (3,618), (7,1770), all 227 parameter tensors and
input/checkpoint gradients. Keep unchanged per-jet bounds .002/.002, per-tensor
gradient bounds .01/.001 and strict FP32/FP64/CE rules. A failure blocks admission
without retuning seeds, outputs, backend settings or tolerances.

Raw numerical proof must authenticate the complete precision manifest and actual
named GEMM operands/outputs and exact GELUs for these four FP32 maps and 73 FP16
maps. Summary and the initially queued dispatcher independently reconstruct the
complete source/job/environment/GPU-bound evidence. Old, forged or relabelled
proofs/checkpoints are rejected. Local CPU evidence cannot admit production.

Native Ranger/LR, global batch 512, 1M attempted updates, 50 committed checks,
unchanged data/information/preprocessing/streams, CE-only objective, validation
selection and evaluation remain fixed. Full measured walltime in one allocation
is the default, within existing resource/storage limits, with complete-state
recovery. No shortened work, silent cap increase, extra full control or test
access is authorized. Qualification, numerical health, restart, capacity and
measured-runtime gates remain required. Any final comparison must disclose the
precision exception and cannot claim an isolated architectural effect.

Implementation/testing approval does not itself submit jobs. Later queueing uses
prepare -> benchmark -> summary/admission -> initially dependent dispatch ->
exactly one candidate production chain -> completion gate -> evaluation ->
reporting. A failed/missing benchmark cannot unlock automatic production.
