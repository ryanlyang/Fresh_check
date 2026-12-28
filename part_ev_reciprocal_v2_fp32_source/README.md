# Reciprocal v2 with adopted FP32 macros

See [the adoption record](ADOPTION_20261227.md) for the user's approval,
actual diagnostic evidence and precise scope. This source view applies the
reviewed subclass to fresh reciprocal-v2 candidate instances; the original
full State-EV control and upstream module globals remain unchanged.
A parameter-free profiling subclass sets and restores the native phase across
the pure call using actual autograd execution, retaining its original
recomputation label on workers without inherited Python contexts. It delegates
all arithmetic and autocast behavior to the reviewed implementation.

The precision audit requires all outside-core
modules at the original activation dtype, all six contractions in each of four
macro scopes in FP32, FP32 statistics/updates, and every checkpoint recomputation.
Master weights, inventories and backend flags retain their original rules.
Repeated inference forwards have an ordered per-forward observation ledger:
each forward independently requires all six contractions in every core scope,
and the sum must match the observed functional totals. The benchmark reader
binds the ledger length to the actual twenty/100/three-step timing window.
Training keeps its single-forward/six-recomputation requirement.
Raw execution evidence records the actual checkpoint/eager roles. Complete-state
restart rejects a missing precision descriptor or a changed live macro class,
step count or checkpoint setting before restoring all original state.

The full source-level numerical proof retains all original full-model gradient,
force/forward, independent scalar FP64, geometry/mass and fixed256 checks.
Both powers of the 80-case core bank are replayed from fresh authenticated raw
packets against independently regenerated CPU FP32/FP64 scalar programs.
Only source code is imported from the diagnostic: no old tensors, learned
weights, report flags or dataset copies enter the fresh campaign.

[The SPORC route](../part_ev_reciprocal_v2_fp32_sporc/README.md) requests the unchanged complete
benchmark and preserves all production admission and storage limits.
