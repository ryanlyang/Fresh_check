# Latent common-origin tracking: conditional implementation, audit blocked

Independent full, noncompact, all-eight LW State-EV candidate on one Tigris
GH200. **The measurement prerequisite is unresolved. Do not queue a GPU or
production campaign yet.** There is no override or admitted producer profile.

See [implementation decisions](IMPLEMENTATION_DECISIONS.md) and the scientific
[plan](../part_ev_state_compare/LATENT_COMMON_ORIGIN_TRACKING_PLAN.md). The former
records source evidence, exact blockers and the limited meaning of local tests.
The subsequent [public-source audit](PUBLIC_SOURCE_AUDIT.md) resolves several
original questions, but identifies a real pre09/pre12 definition difference
and stored-momentum curvature caveat. It does not certify the dataset producer
or enable production.

## Implemented conditional mechanism

Four fitted origins plus fixed prompt/unassigned routes; contextual memberships;
FP64 conditional curvature-aware observation map; clipping-aware processed-space
residuals; three routing rounds with three differentiable damped robust updates
each; support/conditioning gates; tiled final-quadratic row deletion; H6 feedback
and invariant native-plus-origin readout. No extra measurements or supervision.
Heads are FP32, native training uses the existing AMP policy. Two new output
heads start at zero; native inputs, blocks and class attention are preserved.
Total **2,365,872 parameters**, including 38,410 added.

The implementation contains no generic-clustering fallback, learned sign
adapter, detached solve, inferred covariance matrix or vertex-precision claim.
Deleted-tangent innovations are not true nonlinear leave-one-out predictions
and are not independent of contextual states. The scalar-helix and nonlinear
fit references are synthetic mathematical tests, not dataset certifications.

## Read-only commands that are usable now

From the repository on Tigris (or locally using its Python for inspection):

```bash
cd /home/ryreu/atlas/Fresh_check
ORIGIN_ROOT="${PWD}/checkpoints/part_ev_origin_tracking/origin_seed101_$(date -u +%Y%m%dT%H%M%SZ)"

bash sbatch/submit_part_ev_origin_tracking.sh \
  --mode audit --output "${ORIGIN_ROOT}"

bash sbatch/submit_part_ev_origin_tracking.sh \
  --mode plan --platform tigris --output "${ORIGIN_ROOT}"
```

These do not write an output, open datasets or submit jobs. `audit` reports the
source-backed unresolved list. `plan` reports the candidate resources and owned
remaining-output storage budget but explicitly reports measurement admission as
blocked. Supplying `--audit-evidence file.json` permits inspection of supplied
assertions/hash only; it **does not** confer scientific authority.

## Conditional pipeline interface—not a current queue instruction

Only after a reviewed, source-backed dataset geometry profile, frozen certificate
and producer fixtures have been implemented and independently validated will
the intended interface be:

```bash
# NOT READY: currently fails before source freezing or any Slurm submission.
bash sbatch/submit_part_ev_origin_tracking.sh \
  --mode pipeline --platform tigris \
  --audit-evidence /path/to/future/reviewed/measurement_audit.json \
  --output "${ORIGIN_ROOT}" --reviewed

# For a future frozen campaign only:
bash sbatch/submit_part_ev_origin_tracking.sh --mode review --output "${ORIGIN_ROOT}"
bash sbatch/submit_part_ev_origin_tracking.sh --mode status --output "${ORIGIN_ROOT}"
```

`pipeline` is designed to queue CPU prepare (2 h), one-GH200 benchmark (5 h 30 m),
CPU summary (15 min) and dependent CPU dispatch (30 min) in the initial
submission. Summary independently reconstructs gates from authenticated raw
evidence; dispatch reconstructs them again. Only then does dispatch submit
exactly one train -> evaluate -> report chain. Benchmark completion or an edited
summary is never authority. A disposable native timing run is not an additional
full control training.

Training is fresh seed 101, batch 512, 1,000,000 attempted updates and 50 checks.
Train/evaluate walltimes are measured, include the specified safety margin, and
must fit live partition/account limits; they are not known from CPU tests.
Both production GPU phases use one GH200, 12 CPUs and 128 GiB host RAM. Final
report is CPU only (1 h, 8 GiB). Independent test data stays sealed; the 5M
evaluation is validation, not an independent test.

## Safety and substantive admission

Frozen committed source/dependency closure and independent output root; no old
campaign/environment mutation. Native parameter/source inventories are checked.
Admission includes conditional physics/finite-program/gradient oracles, active
head/8-branch checks, observed FP32/FP64/AMP boundaries, learning, exact full-state
serialization, bounded repeat/resume trajectories, real ROOT/private-loader
cursor replay, transactional validation/selection, retained-graph memory,
full-128/global-batch stress, 4,200 real timed updates, validation, checkpoint
and finite-file I/O, full-size metric reduction and measured storage/runtime.
Dataset geometry/repair audit remains a separate prerequisite, not a model test.

Exactly-once submission uses durable intents. Unknown acknowledgements block
retry; reviewed partial-chain recovery queues only missing tails after Slurm
accounting, never a duplicate training job. Explicit terminal-writer resume
uses full Ranger moments/cache/Lookahead, scaler, all RNG, native BN/modes/
trimmer and stream cursors; no automatic timeout/requeue loop is added.
Validation completion and selected weights commit through a durable restart
pointer. Only two complete restart generations and their referenced selected
weights are kept. Stop/time-limit exit does not authorize evaluation of a
partial training budget.

## Verification

Local verification completed on 2026-12-07 using the existing Python 3.10 /
PyTorch 2.10.0+cpu / NumPy 1.26.4 / SciPy 1.15.3 environment:

- Candidate suite after the public-source follow-up: **161 passed, 1 skipped**
  (the allocated-GPU AMP test). The hardened frozen-source launcher suite also
  passed separately (23 tests); neighboring class-template launcher/protocol
  checks passed (28 tests).
- Neighboring class-template, adaptive-regression and State-EV suites:
  **341 passed, 3 skipped**.
- Both shell wrappers passed Git Bash `bash -n`; read-only audit/plan commands
  ran without creating campaign outputs. No actual jobs were submitted.
- Populated full-model Ranger learning and disk continuation were exercised;
  unit-only loaders/Slurm fixtures are not misreported as ROOT/GH200 evidence.
- An initially incomplete frozen-source unit fixture was corrected to include
  the new geometry/audit files; the final suite has no failing tests. Native
  mixed attention-mask deprecation warnings remain visible, not suppressed in
  production or addressed by changing native attention arithmetic.

Use the existing local verification environment; no installation is needed:

```powershell
$origin_tests = @(rg --files tests -g 'test_part_ev_origin_tracking_*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest $origin_tests -q
```

Tests include independent scalar helix reconstruction, analytical/autograd
Jacobians, finite-fit value/gradient comparison, explicit other-row tangent
rebuilds and their gradients, nonlinear deleted-data reference diagnostics,
saturation/missing/parallel/duplicate/masked/small-jet cases, active-head and
origin/particle permutations, nonzero-bias support gates, checkpointed graph
lifetimes, actual populated Ranger disk continuation, crash/finalization,
immutable snapshots and duplicate/unknown/partial submission handling.
Mocked Slurm/loader tests are labelled unit orchestration, not remote evidence.

Remaining remote-only evidence: producer certification and native train-only
repair audit, actual ROOT replay, GH200 precision/FP64 speed, memory, runtime,
serialization sizes, scheduler feasibility and all classification results.
Queue readiness and performance improvement must not be inferred from CPU tests.
