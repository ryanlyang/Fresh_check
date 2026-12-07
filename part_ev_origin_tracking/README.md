# Latent common-origin compatibility on full LW State-EV

Independent full, noncompact, all-eight LW State-EV candidate on one Tigris
GH200. The benchmark-gated pipeline can be queued **without an exact historical
Delphes tag or external producer certificate**. The observation map is a fixed,
declared geometric inductive bias, not a certified inverse of JetClass's
simulator. This is the full classifier experiment, not a reduced training run.
Queue-ready software is not production admission or evidence of improved accuracy.

See [implementation decisions](IMPLEMENTATION_DECISIONS.md) and the scientific
[plan](../part_ev_state_compare/LATENT_COMMON_ORIGIN_TRACKING_PLAN.md). The former
records the revised contract, required checks and the limited meaning of local tests.
The subsequent [public-source audit](PUBLIC_SOURCE_AUDIT.md) resolves several
original questions, but identifies a real pre09/pre12 definition difference
and stored-momentum curvature caveat. These remain disclosed, nonblocking
physical uncertainties. The source audit alone does not certify the producer
or authorize production; actual input/model and benchmark evidence is required.

## Implemented declared mechanism

Four fitted origins plus fixed prompt/unassigned routes; contextual memberships;
FP64 perigee-inspired curvature-aware observation map; clipping-aware processed-space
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

## Queue on Tigris

Commit/push these changes first, then pull on Tigris. Use a **fresh** output:
old snapshots keep their original code/policy and must not be patched in place.

```bash
cd /home/ryreu/atlas/Fresh_check
git pull --ff-only
ORIGIN_ROOT="${PWD}/checkpoints/part_ev_origin_tracking/origin_seed101_$(date -u +%Y%m%dT%H%M%SZ)"

bash sbatch/submit_part_ev_origin_tracking.sh \
  --mode audit --output "${ORIGIN_ROOT}"

bash sbatch/submit_part_ev_origin_tracking.sh \
  --mode plan --platform tigris --output "${ORIGIN_ROOT}"

bash sbatch/submit_part_ev_origin_tracking.sh \
  --mode pipeline --platform tigris \
  --output "${ORIGIN_ROOT}" --reviewed

# Keep this path for subsequent review/status commands.
printf 'Campaign: %s\n' "${ORIGIN_ROOT}"
squeue --me -o '%.18i %.40j %.12T %.12l %R'
```

`audit` and `plan` are read-only: no campaign creation, data reads or submissions.
Their inspection shows required evidence as pending, not a producer-identity
failure. There is no `--audit-evidence`, force or provenance-waiver option.

After submission (use the saved actual campaign path in later shells):

```bash
bash sbatch/submit_part_ev_origin_tracking.sh --mode review --output "${ORIGIN_ROOT}"
bash sbatch/submit_part_ev_origin_tracking.sh --mode status --output "${ORIGIN_ROOT}"
```

Review exits nonzero while evidence is missing or failed. It does not queue
jobs or trust a green saved summary. Status reads metadata/logs and scheduler
state, not checkpoints or datasets. It shows preparation separately from
nonblocking physical-provenance uncertainty, recorded admission, and progress
toward the next 20k boundary; validation itself has no live percentage.

`pipeline` queues CPU prepare (2 h), one-GH200 benchmark (5 h 30 m),
CPU summary (15 min) and dependent CPU dispatch (30 min) in the initial
submission. Summary independently reconstructs gates from authenticated raw
evidence; dispatch reconstructs them again. Only then does dispatch submit
exactly one train -> evaluate -> report chain **without another manual command**.
Benchmark completion or an edited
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
Admission includes declared-map/finite-program/gradient oracles, active
head/8-branch checks, observed FP32/FP64/AMP boundaries, learning, exact full-state
serialization, bounded repeat/resume trajectories, real ROOT/private-loader
cursor replay, transactional validation/selection, retained-graph memory,
full-128/global-batch stress, 4,200 real timed updates, validation, checkpoint
and finite-file I/O, full-size metric reduction and measured storage/runtime.
The preparation input/model audit is separately authenticated in campaign,
benchmark and production authority. Missing or changed evidence fails closed.
Unknown historical tag and `dataset_geometry_certified=false` are explicitly
allowed; neither can substitute for the actual required checks.

Preparation observes the unchanged native single-process train loader on one
100k-entry file per class. Its two 1% fetches cover **20,000 real training events**,
including native prefetch, with original transforms/padding unchanged. Aggregate
pre-finalizer counters expose nonfinite tracking/direction inputs before Weaver
can repair them; post-finalizer counters check actual channel layout, resolved
preprocessing, ranges, masks, charge/PID consistency, error endpoints, saturation
and support. The observer is always restored. This is a bounded sample, not a
whole-dataset census or physical calibration. No raw tracking fields become
candidate inputs, no event dumps are retained, and no truth branches are read.
Invalid input/repair evidence blocks before model construction; legitimate
low-support jets retain the specified zero-correction behavior.

Exactly-once submission uses durable intents. Unknown acknowledgements block
retry; reviewed partial-chain recovery queues only missing tails after Slurm
accounting, never a duplicate training job. Explicit terminal-writer resume
uses full Ranger moments/cache/Lookahead, scaler, all RNG, native BN/modes/
trimmer and stream cursors; no automatic timeout/requeue loop is added.
Validation completion and selected weights commit through a durable restart
pointer. Only two complete restart generations and their referenced selected
weights are kept. Stop/time-limit exit does not authorize evaluation of a
partial training budget.

## Verification and remaining remote checks

Local verification uses the existing Python 3.10 /
PyTorch 2.10.0+cpu / NumPy 1.26.4 / SciPy 1.15.3 environment:

- Revised candidate suite: **231 passed, 1 skipped** (the allocated-GPU AMP
  test), 2026-12-07. No failing tests remain.
- Neighboring class-template and State-EV suites: **178 passed, 2 skipped**.
- Both shell wrappers passed Git Bash `bash -n`; read-only audit/plan commands
  ran without creating campaign outputs. No actual jobs were submitted.
- Populated full-model Ranger learning and disk continuation were exercised;
  unit-only loaders/Slurm fixtures are not misreported as ROOT/GH200 evidence.
- Initial new test fixtures needed namespace-import, jagged-array, ROOT-writer
  API and unit-authority field corrections; these were corrected before the
  final full successful runs. Native mixed attention-mask/deprecation warnings
  remain visible, not suppressed by changing native attention arithmetic.

The revised-contract suite additionally tests actual native loading from
temporary synthetic ROOT fixtures, pre-repair NaN detection, unchanged
preprocessing/output, restored observers, and complete acceptance/rejection
paths through prepared loading, summary and automatic exactly-once dispatch.
Controller evidence in these tests is explicitly synthetic, not a GH200 result.
The final full run also covers explicit uncertified deployment metadata and
review output preserving failure details and a nonzero exit code.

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

Remaining remote-only evidence: the audit on the **actual** JetClass training
files, actual ROOT/private-loader model replay, GH200 precision/FP64 speed, memory, runtime,
serialization sizes, scheduler feasibility and all classification results.
The historical producer need not be identified to collect that evidence.
No jobs were submitted and no RC environment was changed during implementation.
