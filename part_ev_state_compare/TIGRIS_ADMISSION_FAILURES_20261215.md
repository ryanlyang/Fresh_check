# Tigris admission follow-up, 2026-12-15

All four failed jobs were disposable GH200 benchmarks. Their summaries failed
and the dependent dispatchers could not admit production. The older modes and
regression evaluation/report completions concern separate campaigns. The empty
user queue is not evidence that these four candidates completed full training.

| Candidate | Failed benchmark | Observed blocker | Prospective action |
| --- | --- | --- | --- |
| Scalar/four-vector | 1425634 | Settled restart probe skipped | Single-GH200 bounded native-skip restart proof |
| Particle-field | 1425642 | AMP forward v3 fails for n=3, seed 618 | Frozen-source GH200 forward diagnostic; admission stays blocked |
| Latent forest | 1425133 | Forbidden forest tensor allocation | Shared pair-output-view audit correction already implemented |
| Relational template | 1425650 | Forbidden replicated pair/atom-pair tensor | Port proven native-module/autograd provenance audit |

No architecture, initialization, processed input, gradient, precision scope,
optimizer/LR, batch, 1M-attempt/50-check exposure, checkpoint selection, resource
ceiling, full-walltime policy or production continuation policy changes here.
Old source snapshots and campaigns are retained. No remote command/job,
environment change or independent-test access was performed by this follow-up.
Fresh native source closures include this note and all new proof/audit modules.

## Scalar/four-vector restart

The original GH200 probe required twelve attempts with no AMP skips, even though
the unchanged native scaler can skip after the fixture changes from learning to
continuation. The already-approved SPORC revision is ported into an independent
single-GH200 namespace, with its own versioned policy and raw proof binding.
Production arithmetic and scaler initialization/backoff/growth are unchanged.

The new benchmark path requires twelve successful updates within at most 64
attempts in each uninterrupted/repeat/disk/resumed trial. It uses the same
attempt-indexed synthetic sequence, splits after three successes and performs
FP32 diagnostic validation after four successes. A skip must preserve every
model/master parameter and Ranger moment/cache/slow weight/counter exactly,
while the native scaler backs off and attempted/RNG/trimmer clocks advance.
There is no manual scale reduction, clipped gradient, discarded attempt or
replacement fixture. Production's independent skip/health limits remain intact.

Source/job/science/environment/GPU-bound content-addressed numeric banks retain
the complete model/Ranger state; typed metadata retain modes, RNG, scaler,
counters and every attempt's independently validated health. The controller
reopens the full raw proof and reconstructs its clocks, skip decisions, scale
progression, exact restores, population, fixture hashes, disk/validation
boundaries and original CE/rolling-state bounds. Missing/forged states or green
summaries cannot admit. State/transcript storage remains bounded and the original
overall disposable-probe ceiling still applies. CPU proofs explicitly cannot
claim GH200 authority. The composite admission/science hash changes because it
now binds this restart policy; the model/scientific recipe dictionaries do not.
The legacy local probe interface remains for existing CPU fixtures, and its
old result alone cannot satisfy the new actual benchmark admission path.

### Subsequent scalar/vector validator failure: job 1430905

The user reported that `scalar_vector_s101_restartproof1` recorded both timing
arms and all thirteen correctness check families, then failed with
`NameError: name 'compare_observations' is not defined`. The restart-proof
refactor had removed a local import still needed by the later ROOT-continuation
health comparison. The correction restores that dependency at module scope in
`evidence.py`; the comparison and its existing policy are unchanged.

A regression first reproduced the exact NameError, then exercised the real
controller branch with actual CPU model health observations. It accepts the
existing permitted variation of finite extrema and rejects changed population,
gradient inventory, coverage, nonfinite values and out-of-bound head norms.
Earlier hardware/proof stages are explicitly isolated in this controller fixture;
a mandatory stop after the health comparison prevents it from admitting anything.

The following read-only CPU diagnostic exposed the subsequent overflow-proof
blocker described below. It is retained for provenance; the old record lacks
the now-mandatory populated overflow proof and remains rejected:

```bash
cd /home/ryreu/atlas/Fresh_check
TIGRIS_ENV=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale
env PATH="$TIGRIS_ENV/bin:$PATH" \
  LD_LIBRARY_PATH="$TIGRIS_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONNOUSERSITE=1 \
  "$TIGRIS_ENV/bin/python" -B scripts/diagnose_part_ev_scalar_vector_saved_checks.py \
  --campaign checkpoints/part_ev_scalar_vector/scalar_vector_s101_restartproof1
```

The direct interpreter invocation originally shown here omitted the existing
worker's library path. The user reported SciPy failing to load because
`/lib64/libstdc++.so.6` lacked `GLIBCXX_3.4.32`. That attempt returned
`correctness_revalidation_passed=false`; it did not finish reconstruction or
establish a new numerical failure. The corrected command uses the same existing
environment's `bin`/`lib` precedence and disabled user site as the worker wrapper
and `submission.environment()`, before Python starts. These `env` settings apply
only to this diagnostic process. No packages, permanent environment settings,
source snapshot, numerical policy or production authority are changed. Target
success still requires the returned correctness verdict; this documentation
correction is not an actual Tigris rerun or a claim of admission.

Use the updated checkout after commit/push/pull. This reads authenticated JSON,
frozen source bytes and disposable numerical proof arrays, including saved
model/Ranger state; it does not read ROOT events, run a model, update an optimizer,
use a GPU or contact Slurm. It prints JSON only, retains `authorizes_training=false`
and reports current versus frozen validator hashes. A zero exit status means
only that the saved correctness subset reconstructed successfully. Timing arms,
memory, recommendation, live environment/Slurm and complete benchmark admission
are outside its scope. No complete flag, old source, campaign or admission record
is rewritten. The failed benchmark and summary remain unadmitted; a fresh full
benchmark is still required before automatic production can proceed.

Local verification for this correction: **49 tests passed** across the new
health-branch/diagnostic regressions and existing health/admission tests. After
the final owned-path guard, **34 tests passed** across diagnostic and launcher
tests; these counts overlap. Validator globals resolve, new Python files parse
and Git whitespace checks pass. The only production-code change is the missing
import; health logic, model, initialization, gradients, precision, tolerances,
recipe, resource limits, continuation and full-walltime policies are unchanged.

### Subsequent scalar/vector overflow precondition

With the command-scoped library path corrected, the user's recheck failed at
`Raw allocated-GPU overflow progression`. Its saved forced attempt had scales
32,768 -> 16,384 and Lookahead 0: the first ordinary attempt had skipped, so
the probe had never populated Ranger. Do not accept Lookahead 0 to waive that
precondition. The corrected producer requires one successful ordinary update
within a bounded native-skip prefix, then forces overflow. Its new source-bound
raw proof preserves and independently verifies full model/Ranger states,
scaler/counter history and the successful-update precondition; old evidence
cannot satisfy it. Immediate reconstruction catches proof errors before timing.
The existing `config.science_hash()` and production arithmetic are unchanged;
the new proof version is mandatory in the changed source closure.
Scalar/vector also receives the already established narrow child-ESRCH sampler
correction. See the [implementation record and fresh full-pipeline command](../part_ev_scalar_vector/IMPLEMENTATION_DECISIONS.md#populated-overflow-proof-follow-up-2026-12-15).

## Relational allocation observation

The Tigris observer was missing the native module/autograd provenance already
used by the working SPORC observer. Local full-length reproduction shows it
applying the strict new-head allocation bound to the retained native all-eight
pair stem. The port observes actual
registered native scopes, captures native-logit ancestors for backward,
separates native/head/whole-model maxima, and uses actual autograd-node phase
observation when Python ContextVars are not inherited. Existing checkpoint
recorder propagation is retained. No tensor computation changes.

All existing native and relational size/dtype/layout limits remain enforced;
head allocations do not receive a shape-based native exemption. The GH200
observer has no DDP-bucket allowance. Actual tensor metadata must be well-formed,
operators/dtypes registered, geometry/provenance authentic, and whole maxima
consistent. CPU full-length tests compare actual gradients/RNG exactly with the
unaudited graph and reject oversized heads and forged native records. Existing
SPORC execution code and admitted/failed source snapshots are unchanged.
The failed GH200 JSON does not identify the individual allocation; corrected
actual-GH200 observation remains mandatory. Forest likewise needs a fresh
GH200 benchmark to establish whether its earlier prospective pair-view fix
resolves this frozen campaign's allocation failure.

The complete SPORC relational benchmark is a separate resource result: its
measured single-allocation recommendation was about 715.5 hours against frozen
480-hour per-allocation and aggregate ceilings. These are not GH200 timings and
do not authorize increasing cost ceilings or dividing a requested single job.

## Native relational and scalar/vector log-path follow-up

The user supplied relational benchmark 1430922 (`relational_template_s101_nativeauditfix1`)
with `Actual allocation output paths changed` after all 15 correctness families
and both timing arms were recorded. Actual accounting for preparation 1430921
and the failed benchmark retains the exact canonical submitted `%x_%j` paths.
The native relational and scalar/vector controllers still required expanded
paths only. The existing proven exact-pattern-or-expansion check is now ported
to both allocation identity and unknown-intent reconciliation, with all other
substantive checks retained. The relational sampler also receives the same
narrow child-ESRCH correction. **175 software tests passed**; see the
[relational verification and fresh-pipeline command](../part_ev_relational_template/IMPLEMENTATION_DECISIONS.md#log-path-follow-up-2026-12-15).

The user separately inspected scalar/vector's already-frozen `scalar_vector_s101_overflowproof1`:
its source has no log-path helper. The recorded chain is prepare **1431292**,
benchmark **1431293**, summary **1431294**, dispatch **1431295**. At the last
supplied queue snapshot, preparation was running and the remaining three jobs
were pending. Forest benchmark **1431270** was running independently. No live
state or source is changed by the local code correction; a Git pull cannot
update the old frozen worker. Do not edit that snapshot or grant it production
authority under the new verifier.

To replace the stale scalar/vector tail from the user's terminal, first use
the native pending-state/user filter on these exact old tail IDs and inspect
the resulting queue. This does not request cancellation of its running
preparation or any forest job:

```bash
scancel --state=PENDING --user="$USER" 1431293 1431294 1431295
squeue --me -o '%.18i %.46j %.12T %R'
```

If old benchmark 1431293 is already active, the pending filter is not a request
to stop that active job; review its current state before queuing a duplicate.
Once it is absent and the stale dispatcher cannot launch production, queue a
new scalar/vector pipeline from the committed/pushed/pulled corrected source:

```bash
cd /home/ryreu/atlas/Fresh_check
TIGRIS_ENV=/home/ryreu/miniforge3-aarch64/envs/part_ev_fullscale
env PATH="$TIGRIS_ENV/bin:$PATH" \
  LD_LIBRARY_PATH="$TIGRIS_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  PYTHONNOUSERSITE=1 \
  "$TIGRIS_ENV/bin/python" -B scripts/submit_part_ev_scalar_vector.py \
  --mode pipeline --platform tigris --reviewed \
  --output checkpoints/part_ev_scalar_vector/scalar_vector_s101_overflow_logpathfix1
```

Both fresh pipelines preserve the initial dependent dispatcher, unchanged
scientific recipe and full measured single-allocation production walltime
within existing live/reviewed caps. These are user-run handoff commands; no
remote check, job cancellation/submission, old campaign/source modification,
environment change or independent-test access was performed here.

## Particle-field numerical diagnosis

The supplied raw summary confirms a real failure under the frozen per-jet AMP
forward v3 rule: the first n=3, seed-618 jet has AMP/FP32 logit L2 error
0.00948989 against limit 0.00713327 (ratio 1.33037). AMP/FP64 agrees with that
finding. FP32/FP64 logits agree within about 9.46e-7 maximum coordinate error;
CE comparisons and both n=7 forward comparisons pass. Those passing comparisons
do not excuse the failed n=3 vector or complete production admission.

No tolerance, logit centering/rescaling, learned GEMM precision or native FP16
reduced-precision reduction setting is changed. A new detached launcher runs
the existing full-population forward localization tool on exactly one GH200,
using the failed campaign's original source/interpreter and checking the original
manifest. It records local operator rounded-operand witnesses, layer propagation,
native repeats and diagnostic rounded-linear counterfactuals. The original
native outputs are preserved and the counterfactual is labelled diagnostic.
It requires the native reduction flag to remain True. It performs no backward,
optimizer updates, ROOT reads, checkpoint loading or production submission.
It records actual hardware/software versions; this is descriptive diagnosis,
not a replacement for the frozen environment and full admission checks.

After commit/push/pull, preview on Tigris (no `--submit`):

```bash
cd /home/ryreu/atlas/Fresh_check
python3 scripts/submit_part_ev_particle_field_tigris_forward_diagnostic.py \
  --campaign checkpoints/part_ev_particle_field/particle_field_s101_fullwalltime1 \
  --output diagnostics/particle_field_gh200_forward_1425642_v1
```

Add `--submit` to queue exactly one 30-minute GH200 diagnostic. Reports are
`report.json`, `cases/*.json` and `diagnostic_JOBID.out/.err` inside that fresh
directory. Durable unknown acknowledgements and existing outputs block blind
retries. A diagnostic completion never authorizes training or loosens any gate.

## Fresh pipelines

After local verification and commit/push/pull, scalar/vector and relational
retries need new outputs, for example `scalar_vector_s101_restartproof1` and
`relational_template_s101_nativeauditfix1`. Forest requires the earlier shared
audit fix in a new output such as `forest_gh200_s101_pairviewfix1`. Use each
native launcher's reviewed `--mode pipeline`: preparation, benchmark, summary
and dependent dispatch are queued together. Native full measured production
walltime in one allocation remains the default, conditional on all actual
correctness, numerical, storage, restart, memory and runtime admission gates.
No old failed campaign is edited or used as a substitute for fresh admission.
Particle-field remains diagnostic-only until its genuine numerical failure is
understood. New scientific/numerical exceptions require explicit review.

## Local verification

The existing local Python 3.10.22 / PyTorch 2.10.0+cpu / Weaver-core 0.4.17
environment was reused. The broad combined regression passed **1,046 tests,
with five skips**, in 2,361.09 seconds. The skipped checks require actual CUDA
hardware (single GH200 or two A100s/NCCL), or a usable CPU Gloo transport; they
remain unpassed remote requirements. The final audit/closure pass, after adding
the explicit no-DDP guard, real-autograd context-loss test and frozen note,
passed **90 tests** in 40.78 seconds. These counts overlap and are not summed.

```powershell
$triTests = @(rg --files tests `
  -g 'test_part_ev_scalar_vector*.py' `
  -g 'test_part_ev_relational*.py' `
  -g 'test_part_ev_tigris*.py' `
  -g 'test_part_ev_particle_field*diagnostic.py' `
  -g 'test_part_ev_particle_field_forward_policy.py' `
  -g 'test_part_ev_particle_field_forward_analysis.py' `
  -g 'test_part_ev_particle_field_reduction_pair.py')
& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q $triTests

& .tmp/regression-py310/Scripts/python.exe -B -m pytest -q `
  tests/test_part_ev_relational_template_tigris_audit.py `
  tests/test_part_ev_scalar_vector_launcher.py `
  tests/test_part_ev_relational_template_launcher.py `
  tests/test_part_ev_particle_field_launcher.py -ra
```

Coverage includes complete native CPU FP16-emulation skip/restart trials and
independent raw-state reconstruction; actual injected overflow after disk
restore; exact rejection of tiny changed parameters/moments on a skip; changed
scale/growth/LR/input/RNG/counters/validation/split/profile/source; missing or
changed raw files and all-overflow exhaustion. These are software proofs, not
GH200 numerical qualification. Relational tests compare full-length audited
and unaudited loss, all parameter gradients and RNG exactly; exercise real
autograd nodes with the Python phase deliberately lost; and reject forged
provenance, oversized heads, missing whole-model phases and DDP allowances in
either timing arm. Diagnostic tests cover frozen source, one-GH200 requests,
read-only preview, unknown acknowledgements/duplicate prevention, wrong
hardware/backend rejection and non-admitting CPU execution.

An initial synthetic controller fixture lacked the newly required native
provenance metadata. Its explicitly labelled synthetic records were corrected;
no model or bound was changed to accommodate it. Existing native API/profiler
warnings remain descriptive and do not replace assertions. The final static
check parses all **21 changed Python files**, verifies unchanged scientific,
recipe and resource dictionaries for all four candidates and unchanged content
of **23 protected model/runtime/training files**, and confirms complete native
source lists. The scalar/vector composite hash intentionally changes to bind
the new restart profile. Git whitespace checks pass.

S1 software verification does not establish S2 live submission feasibility or
S3 actual GH200 correctness, memory, numerical health, restart or measured full
runtime. Those gates remain mandatory. No new full training or scientific
performance outcome has been measured here.
