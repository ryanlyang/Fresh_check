# Full covariance-geometry readout on LW State-EV

Independent candidate: 2,450,769 parameters, including a 123,307-parameter late
full-covariance branch. Native all-eight noncompact State-EV, seed 101, batch 512,
1,000,000 attempted Ranger updates and 50 validation checks remain unchanged.
The core uses FP64 moments and exactly twelve scale-compensated Newton–Schulz
steps in four checkpointed three-step segments; new neural layers use FP32.

The matrix is contextual feature covariance, not detector uncertainty,
independent observations or a Gaussian likelihood. Classification gains are
unproven. Queue-ready software is not production admission.

See [the scientific plan](../part_ev_state_compare/COVARIANCE_GEOMETRY_READOUT_PLAN.md)
and [implementation decisions](IMPLEMENTATION_DECISIONS.md).

## Queue after committing/pushing and pulling on Tigris

Use the existing part_ev_fullscale environment. No RC installation is required.
Always choose a fresh output. The normal pipeline queues its dispatch job
immediately, before the benchmark finishes:

```bash
COVARIANCE_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_covariance/covariance_$(date -u +%Y%m%dT%H%M%SZ)"
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only
  bash sbatch/submit_part_ev_covariance.sh \
    --mode plan --platform tigris --output "$COVARIANCE_ROOT"
  bash sbatch/submit_part_ev_covariance.sh \
    --mode pipeline --platform tigris --output "$COVARIANCE_ROOT" --reviewed
)
printf 'Campaign: %s\n' "$COVARIANCE_ROOT"
```

Initial requests: CPU prepare 2h/64 GiB; one-GH200 benchmark 5h30m with a 5h
internal work ceiling; CPU summary 15m/4 GiB; CPU dispatch 30m/4 GiB. GPU workers
use 12 CPUs/128 GiB. After every gate passes, dispatch automatically submits
exactly one fresh candidate train/evaluate/report chain. Train/evaluate hours
come from measured end-to-end evidence plus 30% margin, not assumed throughput.
No full native, diagonal or capacity-control training is silently added.

```bash
bash /home/ryreu/atlas/Fresh_check/sbatch/submit_part_ev_covariance.sh \
  --mode review --output "$COVARIANCE_ROOT"
bash /home/ryreu/atlas/Fresh_check/sbatch/submit_part_ev_covariance.sh \
  --mode status --output "$COVARIANCE_ROOT"
squeue --me -o '%.18i %.40j %.12T %.12l %R'
```

Plan/review/status are read-only; review is intentionally nonzero before full
admission. Status shows committed validation and last logged progress toward the
next 20k boundary, not a fabricated live validation percentage. Keep the printed
actual output path for later shells. Benchmark-only mode deliberately omits
dispatch. Reviewed dispatch/resume/reconcile are recovery paths.

## Safety and evidence

The dispatcher reconstructs admission from authenticated raw records, native
input/source/environment/recipe identities and actual completed benchmark
allocation ownership/name/account/partition/GPU identity. Saved green summaries
or Slurm COMPLETED alone never authorize training. Missing stages, numerical
failures, changed evidence, unknown acknowledgements or ambiguous writers fail
closed. CPU controller fixtures are explicitly synthetic, not GPU measurements.
Slurm accounting availability is required by admission/worker rechecks; it is
not guessed if records are missing or temporarily unavailable.

Full Ranger/RAdam/Lookahead, scaler, RNG, module/trimmer modes and private-loader
cursor continuation are serialized. Exact restoration is separate from bounded
subsequent trajectories. Validation selection is transactional. Two committed
restart generations plus bounded selected references and temporary writes fit
approximately 7.08 GiB total headroom including a 4 GiB operating reserve. No
per-event matrix archive or dataset cache is created. Other speculative output
reservations are advisory, but real free space is checked before large writes.

All sources/dependencies are frozen independently. Existing campaigns, data,
environments and queues are untouched. Full 5M evaluation is validation, not an
independent test. Independent test data remains sealed.

## Verification

Final local results (2026-12-07): **227 passed, 1 CUDA-only skip** for the
candidate. Neighboring class-template/common-origin/soft-radiation suites:
**548 passed, 3 CUDA-only skips**. No test failures remain in those final runs.
Both shell wrappers passed syntax checks; all 37 Python files parsed and all
41 new files passed whitespace/newline checks. Read-only plan preview created
no output. Existing native library deprecation/mask warnings remain unchanged.

Coverage includes independent scalar moments/NumPy finite-program values,
complex-step and full Frechet directions, all twelve iteration states,
same-marginal correlation collisions, rank/small/constant/mask/wrap/permutation
cases, exact nontrivial constant FP32 rows, active full-model gradients and
checkpoint recomputation. Tests reach all twenty new parameter tensors, all
eight State-EV branches and layerwise bias heads. Native initialization/RNG,
sixteen-successful-update Ranger learning, populated exact disk continuation,
validation crash transactions, initially queued dispatch, tampered-evidence/
foreign-allocation rejection and duplicate/unknown/partial submission handling
were exercised. Full batch-512 × 128 branch backward passed on CPU; this is not
a full-model GH200 memory result.

Native-loader preparation/reload used temporary synthetic ROOT inputs and an
explicit unit environment stub, not real JetClass or manufactured GPU admission.
Early ported test-fixture path/profile/multiplicity errors were corrected;
no scientific gate or numerical tolerance was weakened to make tests pass.

Remote-only checks remain: actual JetClass input quality, native environment/
source and GH200 precision, full-capacity allocated/reserved/host memory,
FP64 throughput, real two-worker ROOT/model continuation, serialization sizes/
costs, end-to-end walltime and live scheduler/accounting feasibility. Those
gates run in the pipeline before production. No accuracy/rejection gain or
independent-test result has been demonstrated. No jobs or RC environment changes
were made during implementation.

```powershell
$covariance_tests = @(rg --files tests -g 'test_part_ev_covariance_*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest $covariance_tests -q
```
