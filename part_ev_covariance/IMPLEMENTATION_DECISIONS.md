# Covariance geometry: numerical and operational decisions

The [scientific contract](../part_ev_state_compare/COVARIANCE_GEOMETRY_READOUT_PLAN.md)
is one independent late readout on full noncompact all-eight LW State-EV.
There is no additional full control training and no new input or auxiliary loss.

The scorer linear executes FP32; its actual preactivation and bounded projected
features promote to FP64 before bounded score, normalization, moments and matrix
math. All twelve old-Y/Z updates, symmetrizations and trace compensation stay
attached. Four non-reentrant three-step checkpoints recompute the same program.
Detached Cholesky/root residual checks are health tests, not a spectral solver
or an alternate backward. Exact constant FP32 views and singletons gate the
whole adapter, including biases and native context, to zero.

Learned weights retain their half-uniform floor. Gram covariance is centered,
never a subtraction of raw moments in production. Mean, raw marginal scale,
count, effective support, shrinkage and overall scale remain available. The
528-entry svec keeps signed off-diagonal information. The diagnostic diagonal
ablation diagonalizes C before shrinkage/root, never the already mixed root.
Fixed identity/svec constants are buffers and checked when loading state.

No material scientific departure is planned. Any necessary correction discovered
during verification is recorded here before handoff. Native initialization runs
first; only new modules use isolated SHA-seeded initialization. Scorer and final
output are zero-initialized; active probes deliberately activate them only in
disposable models to test nonzero gradients.

Independent references use explicit weighted outer-product loops, a separately
implemented NumPy twelve-step program and ordinary-transpose complex-step
directions. A value-only eigensystem and Sylvester equation diagnose converged
values/Frechet derivatives, never supply the production root/backward.
[iSQRT-COV](https://arxiv.org/abs/1712.01034) motivates finite pre-normalized,
coupled, post-compensated iteration; its vision results do not establish JetClass
gains. [Song et al.](https://arxiv.org/abs/2105.02498) underscore that numerical
approximation accuracy alone does not establish better classification.

Native input sampling checks the unchanged preprocessing/finite masks/inputs,
not a causal-vector or common-origin geometry certificate: this readout never
interprets tracking features as fitted coordinates. Production invariants,
support/trace/off-diagonal/saturation strata and residual health are recorded
without persistent per-jet matrices. Declared adversarial projected-pattern
fixtures stress the complete model but do not claim active projection gradients;
separate ordinary active/model/learning probes must demonstrate those paths.

Benchmark, independent raw-evidence admission and already queued dispatch remain
isolated. Exactly-once intents, complete continuation, bounded retention,
transactional validation and measured walltime/storage policies use reviewed
native lifecycle patterns without importing another campaign's authority or
weights. Final local verification: 227 passed, 1 CUDA-only skip. Neighboring
campaign regression suites: 548 passed, 3 CUDA-only skips. No final test failures
remain; early ported fixture path/profile/multiplicity errors were corrected
without relaxing numerical gates. Full remote-only limitations appear in README.

Populated checkpoint and deployment-weight writes are measured three times;
admission uses the largest complete observation, including CPU copying, source/
storage rechecks and atomic pointer retention. Timing this work once and assuming
an average filesystem rate would understate the declared conservative projection.
This changes no training exposure, checkpoint interval or retention contract.

The cold-start term measures model/loader initialization and first fetch, not
the entire Slurm/Python/CUDA process launch. Loop windows include fetching,
transfer, forward health, backward/recomputation and optimizer work; validation
and checkpoint I/O are measured separately. Queue gaps, future replay, initial
process/import setup and unmeasured long-run stalls are not exact allocation
timings, and the 30% margin is not a completion guarantee.
