# Distributional class-template matching: independent Tigris campaign

Implements the [scientific plan](../part_ev_state_compare/DISTRIBUTIONAL_CLASS_TEMPLATE_MATCHING_PLAN.md).
One fresh seed-101 candidate production training, not an implicit full control
campaign. Existing models, campaigns, environments, snapshots and queues are
unchanged. No jobs have been submitted.

This implementation is ready for **remote benchmark admission**, not already
admitted production or evidence of a classification gain.

## Model and scientific contract

Full noncompact all-eight LW State-EV remains: **2,327,462 native parameters;
2,356,025 candidate parameters**, adding 28,563 in 23 tensors. Native particle
and class blocks, ordinary EV, rank-32 State-EV, layerwise biases, shared pair
stem, inputs and original classifier execute once.

The late head matches 32-channel constituent features to eight atoms plus a
bounded background bin per class. Each class has an independent allocation
using the same class-independent source masses; classes do not compete for one
cross-class allocation. Half-uniform source floors preserve soft-particle
support, positive target floors prevent disappearing demands, and a shared
per-jet 0.10..0.40 background fraction cannot discard the whole explanation.

Exactly 128 attached log-domain sweeps at entropy 0.25 run with all ten classes
batched together and eight-sweep non-reentrant checkpoint segments. There is
no detached solve, implicit-gradient substitution, adaptive iteration count,
marginal repair or independent-retrieval fallback. Transported summaries,
permutation-invariant atom pooling and the competition gap feed a shared
residual scorer. Only its final output starts at zero; the head still executes.
Singleton corrections are zero. Fractional matching does not guarantee
distinct-particle assignments or independent contextual evidence.

The entire new head runs FP32. Native FP16 autocast, FP32 masters, GradScaler,
Ranger and FP32 validation are preserved. Batch 512, seed 101, the official
100M pool, 1,000,000 attempted updates and fifty 1.28M-event checks every
20k attempts are unchanged. Checks are not dataset epochs. No extra loss,
pretraining, compact/selected substitute, inference labels or extra exposure.

## Queue the automatic pipeline on Tigris

First commit/push these files locally. On Tigris:

~~~bash
(
  set -euo pipefail
  cd /home/ryreu/atlas/Fresh_check
  git pull --ff-only

  TEMPLATE_ROOT="$PWD/checkpoints/part_ev_class_template/template_$(date -u +%Y%m%dT%H%M%SZ)"
  printf 'Campaign: %s\n' "$TEMPLATE_ROOT"

  bash sbatch/submit_part_ev_class_template.sh \
    --mode plan --platform tigris --output "$TEMPLATE_ROOT"

  bash sbatch/submit_part_ev_class_template.sh \
    --mode pipeline --platform tigris --output "$TEMPLATE_ROOT" --reviewed

  squeue --me -o '%.18i %.38j %.12T %.12l %R'
)
~~~

This initially queues **prepare → benchmark → summary → dispatch**.
Summary runs after any benchmark termination but exits nonzero unless the
raw evidence passes. Dispatch depends on successful summary, independently
rechecks admission and automatically queues **one candidate train → evaluate
→ report** chain. No second manual command is needed after a passing benchmark.
Slurm COMPLETED alone or an edited summary cannot authorize training.

Save the printed campaign path. Later:

~~~bash
bash sbatch/submit_part_ev_class_template.sh --mode review --output "$TEMPLATE_ROOT"
bash sbatch/submit_part_ev_class_template.sh --mode status --output "$TEMPLATE_ROOT"
~~~

Plan/review/status are read-only. Status shows committed validations and
percentage to the next attempted-update boundary, not a live percentage of
validation itself.

For benchmarks without automatic production, use --mode benchmark instead of
pipeline and omit --reviewed. A later manual production submission requires:

~~~bash
bash sbatch/submit_part_ev_class_template.sh \
  --mode dispatch --output "$TEMPLATE_ROOT" --reviewed
~~~

The existing interpreter is
/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale/bin/python.
Do not modify an RC environment. Workers use committed, dependency-complete
frozen source, not the live checkout; later pulls cannot alter queued workers.

## Resources, substantive admission and timing

Prepare: 2h CPU, 8 CPUs/64 GiB. Benchmark: 5h30m on **one GH200**,
12 CPUs/128 GiB, with a 5h internal work ceiling. Summary: 15m CPU,
2 CPUs/4 GiB. Dispatch: 30m CPU, 2 CPUs/4 GiB. Train/evaluate:
one GH200, 12 CPUs/128 GiB and measured walltimes. Report: 1h CPU,
2 CPUs/8 GiB. No cross-campaign concurrency cap or hidden segmented training.

Mandatory evidence includes independent constrained-primal, finite-program and
converged references; values/gradients through costs, masses, plans and
summaries; collision, mask, permutation, degenerate and small-jet fixtures;
zero-output native identity and active full-model parity; observed precision;
sixteen successful learning updates; populated Ranger/scaler/RNG disk
roundtrips; bounded later trajectories; actual ROOT replay with model
continuation; validation-selection crash transactions; finite-file I/O and
global metric-memory/timing probes. Invalid masses, atoms or convergence block
backward and optimization. Actual CUDA overflow must preserve skip accounting.

Each disposable native/candidate timing arm has 20 warmup and 4,200 measured
real-stream attempts in four 1k windows plus 200. Active full-128 batch-512
stress, 128k streaming validation, real finite 100k-file predictions and FP32
inference are required. The native arm is a short disposable benchmark, not
an additional full control training; production starts fresh.

GPU allocated/reserved and host memory must stay below 90% of measured limits,
and measured skips below 5%. Incomplete evidence fails closed. The head visits
about 1.51 billion logsumexp inputs per full-capacity forward; small parameter
count is not a speed claim. Profiling lists unreported operators rather than
treating matrix FLOPs as total cost.

Training projection uses the slowest measured window, fifty complete checks,
1,102 restart writes, 51 weight writes and startup, plus 30%. Evaluation
includes finite readers, prediction I/O, weight loading, global metrics and
startup. Recommendations must fit reviewed 480h/24h ceilings and live
partition/account/QoS limits; they are never clamped. Queue gaps, future replay
and unmeasured long-run stalls remain explicit exclusions.

## Restart, transactional retention and bounded storage

Complete state includes model/raw atoms/mass parameters, RAdam moments/cache,
Lookahead slow weights/counter, scaler, Python/NumPy/CPU/CUDA RNG, native
trimming, module modes, private loader generators, stream cursors, attempt/
skip/check counters and selected-check provenance. Training never resumes
from best inference weights alone.

Two restart generations and their referenced selections are retained through
an atomic checksummed index. Validation selection and cursor advancement
commit together; a pre-commit crash reruns that check. A fully committed
budget finalizes without replaying one million batches. Immediate restoration
is exact; later floating trajectories use declared bounds, with exact inputs,
RNG and discrete schedules. Late deterministic stream replay can be expensive.

Initial owned obligation is approximately **7.07 GiB including a 4-GiB reserve**:
two restarts plus a temporary, bounded selected/final weights, one set of
5M prediction chunks, 2 GiB disposable probes, source/logs/metadata. Actual
serialization sizes are checked. Foreign speculative reservations are
advisory; unrelated files cannot pay down this run's obligations. No old
dataset, checkpoint or environment is deleted.

Cooperative warning/deadline checkpoints at an attempted-update boundary and
exits nonzero for incomplete training, blocking dependent evaluation. Hard
kill can roll back to the latest durable generation.

After every old chain job is terminal, reviewed recovery is:

~~~bash
bash sbatch/submit_part_ev_class_template.sh \
  --mode resume --output "$TEMPLATE_ROOT" --reviewed

# Only after explicitly auditing a corrupt latest generation:
bash sbatch/submit_part_ev_class_template.sh \
  --mode resume --output "$TEMPLATE_ROOT" --reviewed --use-previous
~~~

Unknown/live jobs block recovery; it never silently resets a partial run.
Ambiguous sbatch replies leave durable unknown intents. Do not delete journals
and retry: inspect Slurm and explicitly reconcile the exact matching job.
Reviewed resume tails are bounded at eight, not an infinite requeue loop.

## Evaluation and verification boundaries

First maximum validation accuracy selects one complete model. Final evaluation
authenticates resumable chunks for all fifty finite 100k validation files and
computes global accuracy, OVO/OVR AUC, confusion and native class-wise rejection
working points, thresholds, counts and conditional counting intervals. Zero
QCD survivors do not give a precise infinite rejection.

Full-5M validation overlaps selection and is **not independent test**. The
independent 20M split remains sealed. Additional full controls, scientific
ablations and repeated seeds require separate authorization.

Local verification uses the pre-existing Python 3.10 / PyTorch 2.10 CPU /
SciPy / Weaver environment:

~~~powershell
$templateTests = @(rg --files tests -g 'test_part_ev_class_template_*.py')
& .tmp/regression-py310/Scripts/python.exe -m pytest @templateTests -q
~~~

CPU tests do not establish GH200 FP16 behavior, actual CUDA overflow/restart
behavior, real ROOT throughput, GPU peaks or live Slurm feasibility. These
remain mandatory remote gates. No classification improvement is claimed.

### Verification record, 2026-12-07

- Candidate suite: **115 passed, 1 CUDA-only skip**.
- Neighboring regression and State-EV comparison suites: **226 passed,
  2 CUDA-only skips**.
- New Python modules compile; both shell wrappers pass bash syntax checks.
- Read-only local plan succeeds without writing an output or submitting jobs.
- Frozen dependency-closure tests import/build without the live checkout;
  fake-Slurm tests cover automatic dispatch, partial tails and ambiguous replies.

No material scientific design change was needed. Engineering hardening includes
actual-stream model continuation in the remote benchmark, explicit full-model
marginal-failure/AMP-overflow probes, selection/publication crash transactions,
production-path symlink rejection and cleanup of exact owned hard-kill
temporary namespaces. Unknown/user files are not reclaimed.

The real ROOT/GH200/Slurm checks are implemented but were **not run locally**.
Unit stream/Slurm fixtures test orchestration, not remote performance. Existing
Weaver deprecation warnings remain; they were not hidden by changing its code
or the environment.
