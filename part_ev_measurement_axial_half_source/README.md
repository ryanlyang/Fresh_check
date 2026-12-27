# Axial half-checkpoint source view

This is the original measurement-axial computation with the user-authorized
checkpoint schedule from diagnostic 22265945: outer whole-stage checkpoints
off; query-32 tile checkpoints on stages 0, 2, 4 and 6. All eight stages, four
width-64 families, native class blocks, 2,539,618 parameters / 595 tensors,
dropout draws, FP16 learned maps, FP32 reductions, masks and equations remain.
The native control is unchanged. Explicit `checkpointed=False` references are
genuinely eager and are never used as the timed candidate.

Original code is imported or executed in independent, allowlisted module
namespaces, without changing upstream globals/factories. The stage adapter is
the reviewed diagnostic implementation. A parameter-free particle subclass
only labels actual backward tile recomputation with `axial.recompute`, retaining
the full profiling gate after removal of outer checkpoints. It does not alter
tensor operations, RNG or checkpoint settings.

The execution proof records the actual half/eager schedules and compares logits,
all gradients, BN update counts and RNG under the existing bounds. Restart
modes additionally record the exact execution descriptor; validation and restore
reject missing/wrong descriptors or changed live masks. The original full-state
validator still checks its complete native field set after this extra field is
independently checked. No original tolerance is changed.

The source schema and science/task identities are distinct. Old snapshots,
failed benchmarks, active runs and original source defaults remain untouched.
The associated [SPORC controller](../part_ev_measurement_axial_half_sporc/README.md)
is restricted to a fresh prepare/benchmark/summary chain. This change does not
implement or schedule production training or change its walltime/continuation
policy.
