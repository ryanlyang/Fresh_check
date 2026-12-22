# Reciprocal v2 scientific source view

This namespace connects the approved v2 initializer and qualification policies
to the independent two-A100 port. It never mutates v1 module globals. The model
is exactly `part_ev_reciprocal_refinement_v2.model`, with eta initially .0625.
Pure mathematics, observation hooks and fixed synthetic fixtures retain their
original implementations. Observation ContextVars must refer to the original
objects used by the model; duplicating their globals would silently lose witnesses.

Native proof, restart and control templates execute in this namespace when they
need its model/config identity. The full upstream template files and every
dependency are frozen. The separate port binds the existing reviewed distributed
execution templates into its own namespace. Each namespace has independent
configuration, state and artifact authority.

The source proof adapter adds exact fixed256 parameter/input-gradient unscaling
and the [adopted 80-case core policy](../part_ev_reciprocal_refinement_v2/CORE_QUALIFICATION_POLICY.md).
Every original force/gradient/geometry/forward comparison remains required.
The source precision adapter retains the original module/count checks, uses the
corrected standalone phase observer and also checks all learned recomputation
dtypes. The distributed port uses its existing autograd-node-aware observer,
with the same source dtype/count validator.

Explicit underscored CPU-emulation helpers exist only for mathematical tests;
the actual benchmark rejects CPU AMP proofs. They have no command-line option
and cannot establish actual CUDA execution or production admission. A consumer
reconstructs all raw data independently. The enclosing pipeline also binds
rank/job/hardware/environment/source and actual scheduler allocations.

No full control training is added. Production uses the fresh initializer and
unchanged CE/Ranger/GradScaler recipe, never learned diagnostic weights. See
[the SPORC port](../part_ev_reciprocal_refinement_v2_sporc/README.md) for the
benchmark, production, restart and evaluation gates.
