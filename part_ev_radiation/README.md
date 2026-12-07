# Soft-radiation coherence on full LW State-EV

Independent candidate: four refined hard axes, paired antenna versus additive
emitter radiation, pT/count views, retained amplitude and a gated late readout.
2,420,976 parameters; full noncompact all-eight State-EV, seed 101, batch 512,
1,000,000 attempted updates and fifty validation checks on one Tigris GH200.
These are not dataset epochs. No extra full control training is submitted.

See the [scientific plan](../part_ev_state_compare/SOFT_RADIATION_COHERENCE_PLAN.md)
and [implementation decisions](IMPLEMENTATION_DECISIONS.md). This is not a
certified colour graph, shower likelihood or IRC-safe model. Performance gains
are unproven; queue readiness is not production admission.

## Queue on Tigris after commit/push/pull

Use the existing `part_ev_fullscale` interpreter; no environment installation
or modification is needed. Always use a fresh output; do not patch a frozen
campaign after its benchmark.

```bash
RADIATION_ROOT="/home/ryreu/atlas/Fresh_check/checkpoints/part_ev_radiation/radiation_$(date -u +%Y%m%dT%H%M%SZ)"
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only
  bash sbatch/submit_part_ev_radiation.sh \
    --mode plan --platform tigris --output "$RADIATION_ROOT"
  bash sbatch/submit_part_ev_radiation.sh \
    --mode pipeline --platform tigris --output "$RADIATION_ROOT" --reviewed
)
printf 'Campaign: %s\n' "$RADIATION_ROOT"
```

Initial jobs: CPU preparation 2h, one-GH200 benchmark 5h30m (5h internal work
ceiling), CPU summary 15m, dependent CPU dispatch 30m. After substantive
admission, dispatch automatically submits **exactly one candidate** training,
evaluation and CPU report chain without another manual command. Production
walltimes are measured, not guessed. Train/evaluate use one GH200, 12 CPUs and
128 GiB host RAM. CPU report is 1h/8 GiB. The full initial headroom provision is
about 7.08 GiB including operating reserve; unrelated speculative reservations
are advisory, not an automatic aggregate refusal.

```bash
bash /home/ryreu/atlas/Fresh_check/sbatch/submit_part_ev_radiation.sh \
  --mode review --output "$RADIATION_ROOT"
bash /home/ryreu/atlas/Fresh_check/sbatch/submit_part_ev_radiation.sh \
  --mode status --output "$RADIATION_ROOT"
squeue --me -o '%.18i %.40j %.12T %.12l %R'
```

Keep the printed actual path for later shells. Plan/review/status are read-only;
review deliberately returns nonzero until every required check passes. Plan
previews the automatic pipeline; `--mode benchmark` is the explicit benchmark-only alternative. Status
shows committed checks and the last logged percentage toward the next 20k
training boundary, not a fabricated live validation percentage. `--mode benchmark`
intentionally omits auto-dispatch. Reviewed dispatch/resume/reconcile are recovery
interfaces, not required after a successful normal pipeline.

## Substantive gates and safety

Preparation records the native transform/vector audit and independent CPU
mathematics. Benchmark/summary/dispatch bind its payload/hash to the frozen
candidate, runtime, recipe and input manifests. They require independent value/
gradient checks, equal-additive collision and single-radiator amplitude evidence,
active native/new gradients, observed FP32/FP64/AMP execution, supported full-size
and adversarial backward stress, complete populated Ranger/scaler/RNG/stream
continuation, transactional validation, measured memory/I/O/runtime and bounded
storage. Missing, failed, changed or partial evidence cannot pass by setting a
boolean or observing Slurm COMPLETED. Job IDs/completion are independently
checked against the owned initial submission journal, Slurm owner/account/name/
partition and single-GPU allocation. No historical Delphes tag
or common-origin tracking certificate is needed.

Two full restart generations plus bounded selected references are retained.
Unknown submission acknowledgements require reconciliation; partial tails do
not submit another train. Incomplete/time-limited training exits nonzero and
cannot release evaluation. Native inputs, campaigns, environments and queues
are untouched. Final 5M evaluation is validation, not independent test data;
test evaluation needs separate locked authorization.

## Verification

Run locally using the existing verification environment:

```powershell
$radiation_tests = @(rg --files tests -g 'test_part_ev_radiation_*.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest $radiation_tests -q
```

Local verification includes independent physical/finite-program
references, tied/duplicate seeds, conditional gradients, permutation/boost/
rotation identities, normalization/amplitude collisions, active full-model
gradients and populated Ranger disk continuation. An active branch-only CPU test
also covers batch 512 × 128 particles, without claiming full-model GPU memory.
Controller records in tests are explicitly synthetic, never manufactured GPU
or JetClass admission evidence. Final local results (2026-12-07): **202 passed,
1 CUDA-only skip** for this candidate; neighboring class-template/common-origin
suites: **346 passed, 2 CUDA-only skips**. No test failures remain in those runs.
Both Bash wrappers passed syntax checks; all 36 Python files parsed and all 40
candidate files passed whitespace/newline checks. Read-only plan preview created
no output. Frozen dependency-closure import/build, actual CPU preparation on
synthetic ROOT, initial four-job pipeline, failed-evidence/foreign-allocation
rejection and idempotent candidate dispatch were exercised locally.
Native library deprecation/mask warnings remain; they have not been suppressed
by changing native attention arithmetic.

Remote-only checks remain: quality on actual JetClass files, real GH200 precision,
memory/FP64 throughput, actual ROOT/private-loader model continuation, measured
walltimes/serialization sizes and scheduler feasibility. CPU and synthetic ROOT
tests are not those remote results. No jobs are submitted during implementation
and no RC environment is modified.
