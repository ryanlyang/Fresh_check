# Reciprocal refinement v2: approved initialization diagnostic

On 2026-12-21 the user also adopted the corrected core qualification policy,
after A100 job 22243459 passed its 80 prospective cases. The
[adopted policy](CORE_QUALIFICATION_POLICY.md) governs new v2 snapshots only.
New diagnostic metadata and independent raw reconstruction implement it; old
reports, frozen campaigns and all original numerical error bounds remain intact.

The user approved this version on 2026-12-21 after the original A100 diagnostic
reproduced 28 failed full-trajectory force comparisons with no logits/CE failures.
This is a separately versioned scientific initialization revision. It does not
reclassify the original v1 benchmark as passing.

The only model change is the initial learned internal step in each of the three
macroblocks: `.25 -> .0625`, implemented as `t_raw=log(1/7)` in
`eta=.5*sigmoid(t_raw)`. The range and learnability stay unchanged.
The serialized FP32 `t_raw` is exact to that prescribed
initialization; the computed sigmoid value has ordinary FP32 rounding. This is not
Ranger's learning rate. Kappa initialization .25, RMS epsilon 1e-5, every potential,
reciprocal derivative, anchor, physical pair computation, two early State-EV
blocks, three twice-applied macros, width 128 and both native class blocks remain.
All other parameter/buffer bytes and native/private initialization draws must
match v1. There are still 1,238,324 parameters in 147 tensors. The original package,
four original ports, frozen campaigns and their defaults are unchanged.

The second approved change is to the disposable full-model gradient probe:
multiply its scalar objective by 256 before backward, then divide every FP32
master gradient **and input-feature gradient** by 256. Save the original scaled
arrays and require exact unscaling, complete finite inventories and all original
FP32/FP64/FP16 bounds. There is no adaptive probe scaler, retry, new loss or
optimizer step. Production GradScaler, precision and the JetClass/Ranger recipe
are unchanged. No trained diagnostic weights may initialize a future run.

The scripts in this package prepare a model and **one-A100 diagnostic only**.
The subsequently implemented [independent v2 SPORC port](../part_ev_reciprocal_refinement_v2_sporc/README.md)
provides the full two-A100 benchmark and automatic candidate production pipeline.
It preserves v1 and still requires actual distributed restart, capacity/memory,
real-loader timing and independent admission. No performance gain or full-run
feasibility is inferred from the standalone diagnostic.

## Snapshot and checks

The preparer authenticates the original prepared reciprocal SPORC campaign, copies
its complete source snapshot unchanged, and adds this package and its two
diagnostic scripts in a fresh directory. Original source bytes cannot be replaced
by the overlay. SHA manifests bind all dependencies and the copied original
launch/preparation metadata. The worker authenticates the snapshot before project
imports and again after collection; project imports must remain inside it. CUDA
execution requires the original installed interpreter/environment, one visible
A100, Linux x86_64 and an actual tier3 allocation. No environment is installed or
modified, and no JetClass ROOT files or test data are opened.

The fixed diagnostic checks are:

- Exact initialization difference: only the three `t_raw` values; original
  capacity, q/P/T/retained layers/buffers and RNG behavior remain.
- Independent FP64 full-program values, parameter/input outer gradients and the
  original scalar-energy/finite-difference core checks.
- All three declared nonzero gradient fixtures, every named/head/QKV/scalar unit,
  feature gradients, strict fixed256 unscaling and active-unit coverage.
- All sixteen original forward fixtures and every per-step force/logit/CE
  comparison against both references, at unchanged bounds.
- The adopted 80-case explicit-operand small-denominator force and outer-gradient
  bank, with corrected scalar-backward autocast scope and fixed `2^-20` outer
  downscale, exact unscaling and independent scalar reconstruction. Its original
  operands, time scalars, masks and error bounds are unchanged. The original
  unscaled bank is also collected, with its actual failures retained as history.
- Invalid/structural inputs, permutations and wrapped padding; audited training
  precision and actual checkpoint-versus-eager values/gradients, exact RNG and
  unchanged BN counters during recomputation.
- The original 16-success synthetic CE/Ranger learnability check, maximum 64
  attempted updates, all 147 active tensors, nonzero refinement action and at
  least 1% CE improvement under the same final BN buffers. Optimizer/Lookahead
  state is created after constructing the approved initializer.

Raw tensors are retained separately from source, capped at 2 GiB and 128 MiB per
packet. Storage preflight reserves the full allowance, copied source and 1 GiB
free headroom. Nothing is automatically deleted. Partial collection, changed
source, malformed evidence or environment failure is fatal. Numerical failures
are retained and reported without hiding later cases. Reports distinguish
`complete` (collection finished), `diagnostic_passed` (all listed numerical checks
passed) and `authorizes_training` (always false). CPU emulation is explicitly
labelled and cannot certify CUDA execution.

## A100 retry findings and diagnostic correction

Job 22239929 passed remote preflight, exact initialization, independent
mathematics, all three full-model gradient fixtures, all sixteen full-trajectory
forward fixtures and structural checks. There were zero failed force/logit/CE
comparisons in the full forward bank; its largest printed force ratio was
0.814262. These are synthetic numerical results, not classification results.

The original core force/outer-gradient bank still failed **30/80** cases:
28 nonfinite cases at state scales zero or .001 for N>1, and two finite-bound
failures at N=3/scale .01. The worker then raised during checkpoint precision
auditing, requiring exactly six `refinement.direction_analysis` forward
contractions. It did not reach short learning. The failed audit did not save its
operation counts, so the supplied traceback alone does not identify which
calls were miscounted or certify checkpoint equivalence.

The v2-only observer now labels backward from the logit-gradient boundary using
shared audit state, rather than relying on a Python ContextVar reaching an
autograd worker thread. It still invokes the original module/scope/count/dtype
validator and requires every one of the six learned recomputations. It also
checks recomputed contraction output dtypes explicitly. A real separate-thread
local test reproduces the lost ContextVar and verifies correct backward labels.
Raw audit rows include phase/context discrepancies and thread identities; a
future audit exception saves `results/failed_precision.pt` before exiting.
The later A100 follow-up below passed the corrected checkpoint/recompute audit.
The exact cause of the earlier job's audit error remains unresolved because its
raw operation rows were not saved. No contraction-count requirement is relaxed.

The short-learning probe uses an isolated copy of the original CE/Ranger step
with this observer as its only changed dependency. Seven-step CPU comparisons
across the Lookahead boundary require exact weights, buffers, gradients,
populated Ranger/scaler state, diagnostics and RNG. The original runtime,
packages and frozen campaigns are unchanged.

Before adoption, a separately labelled **prospective investigation** collected
all 80 original core cases. It kept the same inputs, potentials, analytic program,
objective and force/outer-gradient bounds, but corrected two verification
execution details:

- The scalar oracle's internal `autograd.grad` runs outside ambient autocast.
  Its learned forward maps still run under AMP; its prescribed FP32 reductions
  are not inadvertently re-autocast during internal differentiation.
- The disposable outer scalar objective is multiplied by fixed `2^-20` before
  backward outside autocast. Save all seven FP32 scaled leaf gradients and
  require exact division by that scale before comparing the original units.
  This is distinct from full-model scale256 and production GradScaler.

Local CPU emulation passes all 80 prospective cases. Correcting the scope alone
left 28 nonfinite cases. In the original zero-state case N=2/seed2409, finite
FP32 state gradients reach about 3.81e8, while a learned FP16 backward matrix
product overflows. Loss downscaling changes the probe's range, not those
mathematical derivatives. Tiny or otherwise corrupted gradients still have to
pass the unchanged original comparisons and the exact-unscaling checks.

In the completed `_v3` snapshot, these records live in
`investigations.prospective_core_probe` and raw `prospective_core_*.pt` packets.
**They do not replace the original
`checks.core_force_outer_bank`, change `diagnostic_passed`, or authorize
training.** The A100 follow-up below supports a separately reviewed qualification
correction; it cannot retroactively pass either old diagnostic. The current
original numerical gate in that historical snapshot remains failed. The later
adoption below applies only to new v2 snapshots.

## Completed A100 follow-up: job 22243459

The user supplied the report summaries for
`diagnostics/reciprocal_v2_eta00625_20261221_v3/results/report.json` on
2026-12-21. The report identifies actual rank-local A100 execution, job 22243459,
and 86.66556519997539 seconds of diagnostic work. Slurm completed the job in
2 minutes 9 seconds. Collection completed without the earlier audit exception.

| Reported check | Outcome |
| --- | --- |
| Initialization, independent mathematics and structural checks | Passed |
| Full-model gradients | 3/3 cases passed |
| Full-trajectory forward bank | 16/16 cases passed |
| Checkpoint/recomputation | Passed |
| Original core force/outer-gradient bank | 50/80 passed; 30 failed |
| Prospective core investigation | 80/80 passed; no failed cases |
| Short synthetic CE/Ranger learning | 16 attempts, 16 successful updates, 147 active tensors |

The learning check's same-final-BN loss decreased from 2.3460254669189453 to
1.545638084411621. This is synthetic learnability evidence, not JetClass accuracy.
The prospective investigation reports scale `9.5367431640625e-07` (`2^-20`) and
`replaces_original_gate=false`. Accordingly, the overall flags remain
`complete=true`, `diagnostic_passed=false`, `authorizes_training=false`.
The remaining false flag records the retained original core failure; it is not
a collection crash or a failed short-learning check.

These are user-supplied remote summaries, checked against the diagnostic's report
semantics. The remote raw packets have not been retrieved and independently
reauthenticated in this checkout. The matching 30-case failure count alone does
not establish that every failure has the same cause as in job 22239929.

The user subsequently adopted that prospective computation for **new v2
qualification**, versioned as `reciprocal_v2_core_autocast_scope_and_fixed_downscale_v1`:
the same 80 operands, scalar potentials, finite updates, seven gradient leaves
and original-unit error bounds; internal scalar differentiation outside
autocast; fixed outer scale `2^-20`; and authenticated finite scaled/unscaled
gradient evidence with exact unscaling. Learned forward contraction precision,
the approved initializer and production GradScaler remain unchanged. Every
other numerical, memory, restart and runtime gate remains required.

New request/report schemas end in `_v2`, binding the complete adopted policy in
the request, report and combined science/protocol hash. New
`checks.core_force_outer_bank` uses the corrected bank and independent raw
reconstruction. The original unscaled bank is retained under
`investigations.legacy_unscaled_core_force_outer_bank`; its failures are reported
but that superseded execution policy is no longer a second required gate for
new v2 snapshots. The original `_v3` report stays failed and unchanged.

The scalar reconstruction regenerates each original deterministic operand set,
reruns the independent scalar AMP program on CPU and rechecks complete force,
output and seven original-unit gradient arrays. All 80 ordered packet identities,
hashes, shapes, finiteness and exact unscaling must pass. Old prospective packet
identities, truncated banks and consistently forged matching arrays are rejected.
Actual-GPU consumers must require CUDA evidence and separately authenticate
source, job, environment and hardware. A saved green summary is insufficient.

The independent v2 two-A100 port now uses this reconstruction in its benchmark,
summary and dispatch. Its full-capacity memory, distributed restart,
real-loader/validation/checkpoint timing and full-run feasibility still require
actual queued evidence. The standalone diagnostic remains separate from that
production launcher.

## Recorded SPORC diagnostic command

The following is the pre-adoption command for the completed `_v3` attempt, not a
request to requeue it. It prepared a dependency-complete snapshot and submitted exactly one
disposable diagnostic, with one A100, 4 CPUs, 16 GiB and 45-minute walltime.
That frozen attempt uses the old schemas and reports the original required bank.
Current source uses the adopted policy and requires a fresh output directory;
do not rerun this completed attempt. The diagnostic never queues the production
pipeline. Its subshell stops before submission if preparation fails; the preparer
refuses an existing output directory.

```bash
(
set -eu
cd /home/ryreu/atlas/Fresh_check
PY=/home/ryreu/miniconda3/envs/part_ev_screen_sporc/bin/python
D="$PWD/diagnostics/reciprocal_v2_eta00625_20261221_v3"

"$PY" -B scripts/prepare_part_ev_reciprocal_v2_diagnostic.py \
  --campaign "$PWD/checkpoints/part_ev_reciprocal_refinement_sporc/reciprocal_s101_v1" \
  --output "$D"

sbatch --parsable --job-name=reciprocal_v2_diagnostic \
  --partition=tier3 --account=reu-aisocial --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --mem=16G --gres=gpu:a100:1 --time=00:45:00 \
  --no-requeue --output="$D/%x_%j.out" --error="$D/%x_%j.err" \
  --wrap="PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '$PY' -B '$D/source/scripts/run_part_ev_reciprocal_v2_diagnostic.py' --output '$D'"
)
```

When complete, inspect stdout/stderr and `results/report.json`. A numerical
failure can coexist with a successful Slurm exit because collection completed;
the final stdout line explicitly identifies `diagnostic_passed` and failed
sections. An exception writes `results/error.json` when possible and exits
nonzero. Authenticated remote-preflight failures before model execution write
`preflight_error.json` in the diagnostic root. Preserve all previous diagnostic
directories and the original v1 run. The historical `_v3` retry collected the
prospective investigation while retaining the original failed gate; its Slurm
COMPLETED status therefore accompanied `diagnostic_passed=false`. New snapshots
use the adopted bank, with original failures retained as historical investigation.

Job 22239924 failed before model checks because the original diagnostic applied
the artifact no-symlink rule to Conda's interpreter alias. The correction resolves
both the running and recorded executable names strictly and requires the same
existing regular file. Source, metadata and output paths remain symlink-free;
all environment, GPU, precision and numerical checks stay unchanged. Preparation
also checks interpreter identity before creating the diagnostic directory, so a
different executable is rejected before GPU submission. The command above uses
a fresh `_v3` diagnostic directory; it does not patch either failed snapshot
or change the v2 model initializer. The suffix versions the diagnostic attempt,
not the architecture.

## Local verification

Pre-adoption verification after the interpreter, phase-observation and prospective-probe
corrections on 2026-12-21:

```text
pytest -q tests/test_part_ev_reciprocal_v2_probe_diagnostics.py tests/test_part_ev_reciprocal_v2.py
27 passed, 1 skipped (190.13 s)

# Existing local Python 3.10 / PyTorch 2.10 CPU environment:
pytest -q tests/test_part_ev_reciprocal_v2_probe_diagnostics.py
9 passed (18.35 s)

# After final prospective finite/shape rejection checks:
pytest -q tests/test_part_ev_reciprocal_v2_probe_diagnostics.py
9 passed (12.23 s)
```

These tests cover exact v1/v2 parameter differences, unchanged v1/control/RNG,
analytic scaled parameter/input gradients, all three real gradient fixtures,
independent full-program derivatives, malformed/nonfinite evidence, complete
additive snapshots, missing dependencies despite consistent hashes, overwrite
rejection and a complete frozen-worker run outside the checkout. The correction
also tests canonical interpreter identity, rejection of different/missing/relative
executables, preparation failure before output creation, and an authenticated
preflight failure record that is never overwritten and cannot authorize training.
Real symlink creation was skipped because this Windows session lacks permission;
a separate simulated OS-alias test passed while retaining the strict artifact
symlink prohibition. Job 22239929 subsequently passed the actual SPORC preflight.
New tests exercise a real separate backward thread, exact seven-step populated
Ranger/Lookahead/scaler/BN/RNG equivalence, all six learned recomputations,
missing/duplicate/wrong-dtype audit records, exact original-unit core gradients,
nonfinite/tampered/truncated evidence and complete additive source closure.

The final stricter checker independently reauthenticated and reconstructed all
80 prospective raw packets from the complete frozen-worker result: 80 passed,
including the unchanged original force/output/outer-gradient comparisons.
That worker retained about 811.19 MiB of results within the unchanged 2-GiB raw
allowance. The original core gate still had 30 failures and the overall report
remained `complete=true`, `diagnostic_passed=false`, `authorizes_training=false`.

The **software tests** pass. The separate numerical outcome is not an all-pass:
CPU half emulation passed all 16 forward fixtures, all three gradient fixtures
with 215/215 active units in every role, FP64 mathematics, structural cases,
checkpoint recomputation and 16-success CE/Ranger learning. The inherited
small-denominator bank passed 50/80 cases; 30 had numerical failures, including
nonfinite outer-gradient evidence. Its explicit operands/time scalars are
unchanged from v1, so the approved initializer revision does not remove those
requirements. The worker correctly returned `complete=true`,
`diagnostic_passed=false`, `authorizes_training=false` and retained every case.
These CPU results did not certify CUDA behavior. Job 22239929 supplied the partial
A100 evidence documented above; job 22243459 subsequently completed the corrected
phase observer and prospective core investigation on A100, with the outcomes
listed above. The original numerical gate in that frozen report remains failed
despite the prospective 80/80 pass. The adopted policy applies to new snapshots
only. Full two-A100 production admission is still pending.

An initial test incorrectly required the evaluated FP32 sigmoid to equal the
real target exactly. It was corrected to require exact serialized FP32
`log(1/7)` and ordinary machine rounding of its sigmoid. Model code, all
force/gradient tolerances and the approved initialization were not adjusted.
Python syntax, documented Bash syntax and whitespace checks passed. No jobs
were submitted, RC environments changed or independent test data opened.

## Adoption verification

After adopting the policy, 32 distinct local tests passed across the combined
suite and targeted rerun; one real-symlink test was skipped for Windows privilege
limitations. The canonical-alias emulation test still passed. Actual commands:

```text
pytest -q tests/test_part_ev_reciprocal_v2.py tests/test_part_ev_reciprocal_v2_probe_diagnostics.py
30 passed, 1 failed, 1 skipped (251.05 s)

pytest -q tests/test_part_ev_reciprocal_v2.py -k 'missing_overlay_dependency or snapshot_is_additive or changed_or_missing_adopted_policy'
7 passed, 14 deselected (71.09 s)

# Existing local Python 3.10 / PyTorch 2.10 CPU environment:
pytest -q tests/test_part_ev_reciprocal_v2_probe_diagnostics.py
12 passed (31.37 s)
```

The first invocation's failure was a source-copy guard rejection: this document
was edited while the test was freezing its dependencies. The guard correctly
rejected the changed snapshot. With source held fixed, all affected snapshot
checks passed; the rerun also added rejection of a missing policy document even
when the remaining manifest hashes were consistently resealed. No source-change
guard was relaxed.

The combined invocation passed the complete real frozen CPU worker: all eight
required sections, all 80 corrected cases and independent reconstruction, with
the unscaled failures preserved separately. It also passed model/recipe identity,
active gradients, recomputation and exact seven-step populated Ranger equivalence.
Focused tests reject missing/reordered/duplicated cases, old or altered policy
identities, changed bytes, bad scales and consistently forged matching tensor
arrays. A CPU report remains labelled emulation and cannot satisfy the actual
CUDA evidence requirement or authorize training.

All eight changed Python files parsed and whitespace checks passed. The adopted
metadata and new independent reconstruction have not yet been exercised in a
fresh A100 job. They are now integrated into the independent v2 two-A100 port. Job 22243459
tested the predecessor prospective computation; its original report is unchanged.
No jobs were submitted, environments modified or independent test data opened.
